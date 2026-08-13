use std::{
    collections::{BTreeMap, BTreeSet},
    time::Instant,
};

use atlas_backends::{BackendError, DeviceAllocation, DeviceMemoryBackend};
use atlas_checkpoint::{CheckpointIndex, IndexedTensor};
use atlas_core::{ModelPlan, StoredDType, TensorId, TensorRole, WeightGroupId};

use crate::{
    DeviceAllocationSpan, DeviceCleanupFailure, DeviceStore, DeviceStoreCapacity, DeviceStoreError,
    DeviceTensorBuffer, FailureKind, HostStore, HostStoreCapacity, HostTensorBuffer,
    OwnedDeviceAllocation, ResidencyManager, ResidencyState, ResidencyTransition, RoutingDecision,
    RuntimeError, Scheduler, SchedulerAction, StagedDeviceWeightGroup, TierState,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SchedulerActionOutcome {
    HostLoaded { group: WeightGroupId, bytes: u64 },
    HostCacheHit { group: WeightGroupId, bytes: u64 },
    DeviceLoaded { group: WeightGroupId, bytes: u64 },
    DeviceCacheHit { group: WeightGroupId, bytes: u64 },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HostEvictionOutcome {
    group: WeightGroupId,
    bytes: u64,
}

impl HostEvictionOutcome {
    #[must_use]
    pub const fn group(self) -> WeightGroupId {
        self.group
    }

    #[must_use]
    pub const fn bytes(self) -> u64 {
        self.bytes
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DeviceEvictionOutcome {
    group: WeightGroupId,
    bytes: u64,
}

impl DeviceEvictionOutcome {
    #[must_use]
    pub const fn group(self) -> WeightGroupId {
        self.group
    }

    #[must_use]
    pub const fn bytes(self) -> u64 {
        self.bytes
    }
}

struct ExpectedWeightTensor {
    id: TensorId,
    logical_name: String,
    byte_len: u64,
    role: TensorRole,
    stored_dtype: StoredDType,
    shape: Vec<u64>,
}

struct ExpectedWeightGroup {
    tensors: Vec<ExpectedWeightTensor>,
    tensor_ids: BTreeSet<TensorId>,
    byte_len: u64,
}

pub struct Runtime<B: DeviceMemoryBackend> {
    plan: ModelPlan,
    checkpoint: CheckpointIndex,
    residency: ResidencyManager,
    host_store: HostStore,
    device_store: DeviceStore<B::Allocation>,
    device_memory: B,
    expected_groups: BTreeMap<WeightGroupId, ExpectedWeightGroup>,
}

impl<B: DeviceMemoryBackend> Runtime<B> {
    pub fn new(
        plan: ModelPlan,
        checkpoint: CheckpointIndex,
        host_store_capacity: HostStoreCapacity,
        device_store_capacity: DeviceStoreCapacity,
        device_memory: B,
    ) -> Result<Self, RuntimeError> {
        for tensor in plan.tensors() {
            let indexed = match checkpoint.tensor_by_name(tensor.name()) {
                Some(value) => value,
                None => {
                    return Err(RuntimeError::UnresolvedTensor {
                        tensor: tensor.id(),
                        name: tensor.name().to_owned(),
                    });
                }
            };
            if tensor.stored_dtype() != indexed.dtype() {
                return Err(RuntimeError::TensorDTypeMismatch {
                    tensor: tensor.id(),
                    plan_dtype: tensor.stored_dtype(),
                    checkpoint_dtype: indexed.dtype(),
                });
            }
            if tensor.shape() != indexed.shape() {
                return Err(RuntimeError::TensorShapeMismatch {
                    tensor: tensor.id(),
                    plan_shape: tensor.shape().to_vec(),
                    checkpoint_shape: indexed.shape().to_vec(),
                });
            }
        }
        let expected_groups = match build_expected_groups(&plan) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let residency = ResidencyManager::new(plan.weight_groups().map(|group| group.id()));
        let device_id = device_memory.device().id();
        Ok(Self {
            plan,
            checkpoint,
            residency,
            host_store: HostStore::new(host_store_capacity),
            device_store: DeviceStore::new(device_store_capacity, device_id),
            device_memory,
            expected_groups,
        })
    }

    #[must_use]
    pub const fn plan(&self) -> &ModelPlan {
        &self.plan
    }

    #[must_use]
    pub const fn host_store(&self) -> &HostStore {
        &self.host_store
    }

    #[must_use]
    pub const fn device_store(&self) -> &DeviceStore<B::Allocation> {
        &self.device_store
    }

    #[must_use]
    pub const fn device_memory(&self) -> &B {
        &self.device_memory
    }

    pub fn next_actions(
        &self,
        operation_index: usize,
        routing: Option<&RoutingDecision>,
    ) -> Result<Vec<SchedulerAction>, RuntimeError> {
        match Scheduler::next_actions(&self.plan, operation_index, &self.residency, routing) {
            Ok(value) => Ok(value),
            Err(source) => Err(RuntimeError::Scheduler(source)),
        }
    }

    pub fn execute_scheduler_action(
        &mut self,
        action: SchedulerAction,
    ) -> Result<SchedulerActionOutcome, RuntimeError> {
        match action {
            SchedulerAction::EnsureHost { group } => self.ensure_host_group(group),
            SchedulerAction::EnsureDevice { group } => self.ensure_device_group(group),
            SchedulerAction::Execute { .. } => Err(RuntimeError::UnsupportedAction { action }),
        }
    }

    pub fn evict_host_group(
        &mut self,
        group: WeightGroupId,
    ) -> Result<HostEvictionOutcome, RuntimeError> {
        let expected = match self.expected_groups.get(&group) {
            Some(value) => value,
            None => return Err(RuntimeError::UnknownWeightGroup { group }),
        };
        let state = match self.residency.state(group) {
            Some(value) => value,
            None => return Err(RuntimeError::UnknownWeightGroup { group }),
        };
        match state.host() {
            TierState::Resident => {}
            TierState::Absent if self.host_store.group(group).is_some() => {
                return Err(RuntimeError::HostStoreResidencyMismatch {
                    group,
                    host: TierState::Absent,
                    store_present: true,
                });
            }
            host => return Err(RuntimeError::HostStateNotReady { group, host }),
        }
        match self
            .residency
            .apply(group, ResidencyTransition::BeginHostEviction)
        {
            Ok(()) => {}
            Err(source) => return Err(RuntimeError::Residency(source)),
        }
        atlas_utils::info!(
            group_id = group.value(),
            bytes = expected.byte_len,
            "starting host weight-group eviction"
        );
        let removed = match self.host_store.remove_complete_group(
            group,
            &expected.tensor_ids,
            expected.byte_len,
        ) {
            Ok(value) => value,
            Err(source) => {
                let primary = RuntimeError::HostStore { group, source };
                return Err(fail_host_eviction(&mut self.residency, group, primary));
            }
        };
        match self
            .residency
            .apply(group, ResidencyTransition::CompleteHostEviction)
        {
            Ok(()) => {
                atlas_utils::info!(
                    group_id = group.value(),
                    evicted_bytes = removed.byte_len(),
                    resident_bytes = self.host_store.resident_bytes(),
                    "completed host weight-group eviction"
                );
                Ok(HostEvictionOutcome {
                    group,
                    bytes: removed.byte_len(),
                })
            }
            Err(source) => {
                let primary = RuntimeError::Residency(source);
                Err(fail_host_eviction(&mut self.residency, group, primary))
            }
        }
    }

    pub fn evict_device_group(
        &mut self,
        group: WeightGroupId,
    ) -> Result<DeviceEvictionOutcome, RuntimeError> {
        let started = Instant::now();
        let backend_kind = self.device_memory.device().backend().name();
        let device_ordinal = self.device_memory.device().ordinal();
        let expected = match self.expected_groups.get(&group) {
            Some(value) => value,
            None => return Err(RuntimeError::UnknownWeightGroup { group }),
        };
        let state = match self.residency.state(group) {
            Some(value) => value,
            None => return Err(RuntimeError::UnknownWeightGroup { group }),
        };
        match state.device() {
            TierState::Resident => {}
            TierState::Absent if self.device_store.group(group).is_some() => {
                return Err(RuntimeError::DeviceStoreResidencyMismatch {
                    group,
                    device: TierState::Absent,
                    store_present: true,
                });
            }
            device => return Err(RuntimeError::DeviceStateNotReady { group, device }),
        }
        match self
            .residency
            .apply(group, ResidencyTransition::BeginDeviceEviction)
        {
            Ok(()) => {}
            Err(source) => return Err(RuntimeError::Residency(source)),
        }
        atlas_utils::info!(
            group_id = group.value(),
            bytes = expected.byte_len,
            "starting device weight-group eviction"
        );
        let removed = match self.device_store.remove_complete_group(
            group,
            &expected.tensor_ids,
            expected.byte_len,
        ) {
            Ok(value) => value,
            Err(source) => {
                let primary = RuntimeError::DeviceStore { group, source };
                return Err(fail_device_eviction(&mut self.residency, group, primary));
            }
        };
        let evicted_bytes = removed.allocation_bytes();
        let mut allocations = removed.into_allocations();
        let mut failures = ReleaseFailures::none();
        release_all(&mut self.device_memory, &mut allocations, &mut failures);
        // Any allocation whose explicit release failed is still live here and
        // receives exactly one Drop fallback as this vector is dropped.
        let uncertain_bytes = failures.uncertain_bytes();
        drop(allocations);
        // `remove_complete_group` already returned these bytes to the pool. Any
        // whose release did not confirm must be withheld again immediately.
        let quarantine_failure =
            quarantine_uncertain_bytes(&mut self.device_store, group, uncertain_bytes);
        if let Some((source, additional)) = failures.into_primary() {
            let primary = RuntimeError::DeviceRelease {
                group,
                additional_failures: additional,
                source,
            };
            let failed = fail_device_eviction(&mut self.residency, group, primary);
            return Err(match quarantine_failure {
                Some(store) => RuntimeError::DeviceCleanup {
                    group,
                    detail: Box::new(DeviceCleanupFailure::new(
                        Box::new(failed),
                        None,
                        0,
                        Some(store),
                        None,
                    )),
                },
                None => failed,
            });
        }
        match self
            .residency
            .apply(group, ResidencyTransition::CompleteDeviceEviction)
        {
            Ok(()) => {
                atlas_utils::info!(
                    group_id = group.value(),
                    evicted_bytes = evicted_bytes,
                    resident_bytes = self.device_store.resident_bytes(),
                    backend_kind = backend_kind,
                    device_ordinal = device_ordinal,
                    elapsed_microseconds = elapsed_microseconds(started),
                    "completed device weight-group eviction"
                );
                Ok(DeviceEvictionOutcome {
                    group,
                    bytes: evicted_bytes,
                })
            }
            Err(source) => {
                let primary = RuntimeError::Residency(source);
                Err(fail_device_eviction(&mut self.residency, group, primary))
            }
        }
    }

    pub fn recover_host_group(&mut self, group: WeightGroupId) -> Result<(), RuntimeError> {
        if !self.expected_groups.contains_key(&group) {
            return Err(RuntimeError::UnknownWeightGroup { group });
        }
        let state = match self.residency.state(group) {
            Some(value) => value,
            None => return Err(RuntimeError::UnknownWeightGroup { group }),
        };
        let store_present = self.host_store.group(group).is_some();
        let reservation_group = self.host_store.reservation_group();
        if store_present || reservation_group.is_some() {
            return Err(RuntimeError::HostRecoveryStoreMismatch {
                group,
                store_present,
                reservation_group,
            });
        }
        if !matches!(state.host(), TierState::Failed(_)) {
            return Err(RuntimeError::HostStateNotReady {
                group,
                host: state.host(),
            });
        }
        match self
            .residency
            .apply(group, ResidencyTransition::RecoverHost)
        {
            Ok(()) => Ok(()),
            Err(source) => Err(RuntimeError::Residency(source)),
        }
    }

    /// Returns a failed device tier to `Absent` so it may be retried.
    ///
    /// Recovery is deliberately guarded rather than automatic: it refuses to
    /// run while the store still owns buffers or a reservation is active,
    /// because that would hide a real ownership leak behind a state reset.
    pub fn recover_device_group(&mut self, group: WeightGroupId) -> Result<(), RuntimeError> {
        if !self.expected_groups.contains_key(&group) {
            return Err(RuntimeError::UnknownWeightGroup { group });
        }
        let state = match self.residency.state(group) {
            Some(value) => value,
            None => return Err(RuntimeError::UnknownWeightGroup { group }),
        };
        let store_present = self.device_store.group(group).is_some();
        let reservation_group = self.device_store.reservation_group();
        if store_present || reservation_group.is_some() {
            return Err(RuntimeError::DeviceRecoveryStoreMismatch {
                group,
                store_present,
                reservation_group,
            });
        }
        if !matches!(state.device(), TierState::Failed(_)) {
            return Err(RuntimeError::DeviceStateNotReady {
                group,
                device: state.device(),
            });
        }
        match self
            .residency
            .apply(group, ResidencyTransition::RecoverDevice)
        {
            Ok(()) => Ok(()),
            Err(source) => Err(RuntimeError::Residency(source)),
        }
    }

    #[must_use]
    pub fn residency_state(&self, group: WeightGroupId) -> Option<ResidencyState> {
        self.residency.state(group)
    }

    #[must_use]
    pub fn indexed_tensor(&self, logical_name: &str) -> Option<&IndexedTensor> {
        self.checkpoint.tensor_by_name(logical_name)
    }

    fn ensure_host_group(
        &mut self,
        group: WeightGroupId,
    ) -> Result<SchedulerActionOutcome, RuntimeError> {
        let expected = match self.expected_groups.get(&group) {
            Some(value) => value,
            None => return Err(RuntimeError::UnknownWeightGroup { group }),
        };
        let state = match self.residency.state(group) {
            Some(value) => value,
            None => return Err(RuntimeError::UnknownWeightGroup { group }),
        };
        let store_present = self.host_store.group(group).is_some();
        match (state.host(), store_present) {
            (TierState::Resident, true) => {
                match self.host_store.validate_complete_group(
                    group,
                    &expected.tensor_ids,
                    expected.byte_len,
                ) {
                    Ok(()) => {}
                    Err(source) => {
                        return Err(RuntimeError::HostStoreContentsMismatch {
                            group,
                            host: TierState::Resident,
                            source,
                        });
                    }
                }
                atlas_utils::info!(
                    group_id = group.value(),
                    bytes = expected.byte_len,
                    cache_result = "hit",
                    "host weight-group cache hit"
                );
                return Ok(SchedulerActionOutcome::HostCacheHit {
                    group,
                    bytes: expected.byte_len,
                });
            }
            (TierState::Resident, false) | (TierState::Absent, true) => {
                return Err(RuntimeError::HostStoreResidencyMismatch {
                    group,
                    host: state.host(),
                    store_present,
                });
            }
            (TierState::Absent, false) => {}
            (host, _) => return Err(RuntimeError::HostStateNotReady { group, host }),
        }
        atlas_utils::info!(
            group_id = group.value(),
            bytes = expected.byte_len,
            tensor_count = expected.tensors.len(),
            available_bytes = self.host_store.available_bytes(),
            cache_result = "miss",
            "host weight-group cache miss"
        );
        match self.host_store.reserve_group(group, expected.byte_len) {
            Ok(()) => {}
            Err(crate::HostStoreError::CapacityExceeded { .. }) => {
                return Err(RuntimeError::InsufficientHostCapacity {
                    group,
                    required: expected.byte_len,
                    available: self.host_store.available_bytes(),
                });
            }
            Err(source) => {
                return Err(RuntimeError::HostStore { group, source });
            }
        }
        match self
            .residency
            .apply(group, ResidencyTransition::BeginHostLoad)
        {
            Ok(()) => {}
            Err(source) => {
                return Err(cancel_host_reservation_after_begin_failure(
                    &mut self.host_store,
                    group,
                    source,
                ));
            }
        }
        atlas_utils::info!(
            group_id = group.value(),
            bytes = expected.byte_len,
            tensor_count = expected.tensors.len(),
            "starting host weight-group load"
        );
        let mut buffers = Vec::with_capacity(expected.tensors.len());
        for tensor in &expected.tensors {
            atlas_utils::debug!(
                group_id = group.value(),
                tensor_id = tensor.id.value(),
                tensor = tensor.logical_name,
                requested_bytes = tensor.byte_len,
                "loading host tensor payload"
            );
            let payload = match self
                .checkpoint
                .read_tensor_payload_exact(&tensor.logical_name, tensor.byte_len)
            {
                Ok(value) => value,
                Err(source) => {
                    let primary = RuntimeError::Checkpoint {
                        group,
                        tensor: tensor.id,
                        source,
                    };
                    return Err(fail_host_load(
                        &mut self.host_store,
                        &mut self.residency,
                        group,
                        true,
                        primary,
                    ));
                }
            };
            atlas_utils::debug!(
                group_id = group.value(),
                tensor_id = tensor.id.value(),
                tensor = tensor.logical_name,
                retained_shard_id = payload.shard_id().value(),
                requested_bytes = tensor.byte_len,
                payload_read_bytes = payload.byte_len(),
                "loaded host tensor payload"
            );
            buffers.push(HostTensorBuffer::new(tensor.id, payload));
        }
        match self
            .host_store
            .commit_group(group, &expected.tensor_ids, expected.byte_len, buffers)
        {
            Ok(()) => {}
            Err(source) => {
                let primary = RuntimeError::HostStore { group, source };
                return Err(fail_host_load(
                    &mut self.host_store,
                    &mut self.residency,
                    group,
                    true,
                    primary,
                ));
            }
        }
        match self.host_store.validate_complete_group(
            group,
            &expected.tensor_ids,
            expected.byte_len,
        ) {
            Ok(()) => {}
            Err(source) => {
                let primary = RuntimeError::HostStore { group, source };
                return Err(fail_committed_host_load(
                    &mut self.host_store,
                    &mut self.residency,
                    group,
                    primary,
                ));
            }
        }
        match self
            .residency
            .apply(group, ResidencyTransition::CompleteHostLoad)
        {
            Ok(()) => {
                atlas_utils::info!(
                    group_id = group.value(),
                    loaded_bytes = expected.byte_len,
                    resident_bytes = self.host_store.resident_bytes(),
                    "completed host weight-group load"
                );
                Ok(SchedulerActionOutcome::HostLoaded {
                    group,
                    bytes: expected.byte_len,
                })
            }
            Err(source) => {
                let primary = RuntimeError::Residency(source);
                Err(fail_committed_host_load(
                    &mut self.host_store,
                    &mut self.residency,
                    group,
                    primary,
                ))
            }
        }
    }

    /// Stages a complete host-resident weight group onto the device.
    ///
    /// Preflight runs in a fixed order so that device capacity pressure never
    /// touches residency state or the backend: device agreement, validated
    /// cache hit, host agreement, complete host source, capacity reservation,
    /// and only then `BeginDeviceTransfer`.
    fn ensure_device_group(
        &mut self,
        group: WeightGroupId,
    ) -> Result<SchedulerActionOutcome, RuntimeError> {
        let started = Instant::now();
        let backend_kind = self.device_memory.device().backend().name();
        let device_ordinal = self.device_memory.device().ordinal();
        let expected = match self.expected_groups.get(&group) {
            Some(value) => value,
            None => return Err(RuntimeError::UnknownWeightGroup { group }),
        };
        let state = match self.residency.state(group) {
            Some(value) => value,
            None => return Err(RuntimeError::UnknownWeightGroup { group }),
        };
        let device_present = self.device_store.group(group).is_some();
        match (state.device(), device_present) {
            (TierState::Resident, true) => {
                match self.device_store.validate_complete_group(
                    group,
                    &expected.tensor_ids,
                    expected.byte_len,
                ) {
                    Ok(()) => {}
                    Err(source) => {
                        return Err(RuntimeError::DeviceStoreContentsMismatch {
                            group,
                            device: TierState::Resident,
                            source,
                        });
                    }
                }
                atlas_utils::info!(
                    group_id = group.value(),
                    transferred_bytes = 0_u64,
                    resident_bytes = self.device_store.resident_bytes(),
                    cache_result = "hit",
                    capacity_result = "accepted",
                    backend_kind = backend_kind,
                    device_ordinal = device_ordinal,
                    transfer_result = "completed",
                    elapsed_microseconds = elapsed_microseconds(started),
                    "device weight-group cache hit"
                );
                return Ok(SchedulerActionOutcome::DeviceCacheHit {
                    group,
                    bytes: expected.byte_len,
                });
            }
            (TierState::Resident, false) | (TierState::Absent, true) => {
                return Err(RuntimeError::DeviceStoreResidencyMismatch {
                    group,
                    device: state.device(),
                    store_present: device_present,
                });
            }
            (TierState::Absent, false) => {}
            (device, _) => return Err(RuntimeError::DeviceStateNotReady { group, device }),
        }
        let host_present = self.host_store.group(group).is_some();
        match (state.host(), host_present) {
            (TierState::Resident, true) => {}
            (TierState::Resident, false) | (TierState::Absent, true) => {
                return Err(RuntimeError::HostStoreResidencyMismatch {
                    group,
                    host: state.host(),
                    store_present: host_present,
                });
            }
            (host, _) => return Err(RuntimeError::HostSourceNotReady { group, host }),
        }
        match self.host_store.validate_complete_group(
            group,
            &expected.tensor_ids,
            expected.byte_len,
        ) {
            Ok(()) => {}
            Err(source) => {
                return Err(RuntimeError::HostStoreContentsMismatch {
                    group,
                    host: TierState::Resident,
                    source,
                });
            }
        }
        atlas_utils::info!(
            group_id = group.value(),
            requested_bytes = expected.byte_len,
            tensor_count = expected.tensors.len(),
            available_bytes = self.device_store.available_bytes(),
            cache_result = "miss",
            backend_kind = backend_kind,
            device_ordinal = device_ordinal,
            "device weight-group cache miss"
        );
        // Capacity refusal is ordinary backpressure: it happens before any
        // residency transition and before any backend call, so the device tier
        // stays Absent and the caller may evict and retry.
        match self.device_store.reserve_group(group, expected.byte_len) {
            Ok(()) => {}
            Err(DeviceStoreError::CapacityExceeded { .. }) => {
                atlas_utils::info!(
                    group_id = group.value(),
                    capacity_result = "refused",
                    requested_bytes = expected.byte_len,
                    available_bytes = self.device_store.available_bytes(),
                    backend_kind = backend_kind,
                    device_ordinal = device_ordinal,
                    elapsed_microseconds = elapsed_microseconds(started),
                    "device weight-group capacity refused"
                );
                return Err(RuntimeError::InsufficientDeviceCapacity {
                    group,
                    required: expected.byte_len,
                    available: self.device_store.available_bytes(),
                });
            }
            Err(source) => return Err(RuntimeError::DeviceStore { group, source }),
        }
        match self
            .residency
            .apply(group, ResidencyTransition::BeginDeviceTransfer)
        {
            Ok(()) => {}
            Err(source) => {
                return Err(cancel_device_reservation_after_begin_failure(
                    &mut self.device_store,
                    group,
                    source,
                ));
            }
        }
        let device_id = self.device_memory.device().id();
        let mut staged = StagedDeviceWeightGroup::new(group);
        for tensor in &expected.tensors {
            let bytes = match self.host_store.tensor(group, tensor.id) {
                Some(value) => value.bytes(),
                None => {
                    let primary = RuntimeError::MissingHostTensor {
                        group,
                        tensor: tensor.id,
                    };
                    return Err(fail_device_staging(
                        &mut self.device_store,
                        &mut self.device_memory,
                        &mut self.residency,
                        group,
                        staged,
                        primary,
                    ));
                }
            };
            let mut allocation = match self.device_memory.allocate_device_bytes(tensor.byte_len) {
                Ok(value) => value,
                Err(source) => {
                    let primary = RuntimeError::DeviceAllocation {
                        group,
                        tensor: tensor.id,
                        source,
                    };
                    return Err(fail_device_staging(
                        &mut self.device_store,
                        &mut self.device_memory,
                        &mut self.residency,
                        group,
                        staged,
                        primary,
                    ));
                }
            };
            match self
                .device_memory
                .populate_device_allocation_from_host(&mut allocation, 0, bytes)
            {
                Ok(()) => {}
                Err(source) => {
                    let primary = RuntimeError::DeviceTransfer {
                        group,
                        tensor: tensor.id,
                        source,
                    };
                    // Hand the in-flight allocation to staging first so a single
                    // cleanup path owns every allocation this group created.
                    staged.push_allocation(allocation, tensor.byte_len);
                    return Err(fail_device_staging(
                        &mut self.device_store,
                        &mut self.device_memory,
                        &mut self.residency,
                        group,
                        staged,
                        primary,
                    ));
                }
            }
            // One allocation per tensor is the current staging strategy only.
            // The span is allocation-relative, so a later strategy may place
            // several tensors in one allocation without changing the store.
            let allocation_index = staged.push_allocation(allocation, tensor.byte_len);
            atlas_utils::debug!(
                group_id = group.value(),
                tensor_id = tensor.id.value(),
                tensor = tensor.logical_name,
                transferred_bytes = tensor.byte_len,
                allocation_index = allocation_index,
                allocation_offset = 0_u64,
                backend_kind = backend_kind,
                device_ordinal = device_ordinal,
                "staged device tensor"
            );
            staged.push_tensor(DeviceTensorBuffer {
                tensor_id: tensor.id,
                role: tensor.role,
                logical_name: tensor.logical_name.clone(),
                stored_dtype: tensor.stored_dtype,
                shape: tensor.shape.clone(),
                byte_len: tensor.byte_len,
                device_id,
                span: DeviceAllocationSpan::new(allocation_index, 0, tensor.byte_len),
            });
        }
        match self.device_memory.synchronize_device_transfers() {
            Ok(()) => {}
            Err(source) => {
                let primary = RuntimeError::DeviceSynchronize { group, source };
                return Err(fail_device_staging(
                    &mut self.device_store,
                    &mut self.device_memory,
                    &mut self.residency,
                    group,
                    staged,
                    primary,
                ));
            }
        }
        match self
            .device_store
            .commit_group(group, &expected.tensor_ids, expected.byte_len, staged)
        {
            Ok(()) => {}
            Err(failure) => {
                let (source, recovered) = failure.into_parts();
                let primary = RuntimeError::DeviceStore { group, source };
                return Err(fail_device_staging(
                    &mut self.device_store,
                    &mut self.device_memory,
                    &mut self.residency,
                    group,
                    recovered,
                    primary,
                ));
            }
        }
        match self.device_store.validate_complete_group(
            group,
            &expected.tensor_ids,
            expected.byte_len,
        ) {
            Ok(()) => {}
            Err(source) => {
                let primary = RuntimeError::DeviceStore { group, source };
                return Err(fail_committed_device_group(
                    &mut self.device_store,
                    &mut self.device_memory,
                    &mut self.residency,
                    group,
                    primary,
                ));
            }
        }
        match self
            .residency
            .apply(group, ResidencyTransition::CompleteDeviceTransfer)
        {
            Ok(()) => {
                atlas_utils::info!(
                    group_id = group.value(),
                    transferred_bytes = expected.byte_len,
                    resident_bytes = self.device_store.resident_bytes(),
                    cache_result = "miss",
                    capacity_result = "accepted",
                    backend_kind = backend_kind,
                    device_ordinal = device_ordinal,
                    transfer_result = "completed",
                    elapsed_microseconds = elapsed_microseconds(started),
                    "completed device weight-group transfer"
                );
                Ok(SchedulerActionOutcome::DeviceLoaded {
                    group,
                    bytes: expected.byte_len,
                })
            }
            Err(source) => {
                let primary = RuntimeError::Residency(source);
                Err(fail_committed_device_group(
                    &mut self.device_store,
                    &mut self.device_memory,
                    &mut self.residency,
                    group,
                    primary,
                ))
            }
        }
    }
}

impl<B: DeviceMemoryBackend> Drop for Runtime<B> {
    /// Explicit release is attempted for each allocation; a failed release
    /// leaves that allocation live so its own `Drop` fallback runs exactly
    /// once. Nothing here can be propagated, so only genuinely unrecoverable
    /// shutdown cleanup is reported.
    fn drop(&mut self) {
        for group in self.device_store.resident_groups() {
            match self.device_store.remove_group_unchecked(group) {
                Ok(stored) => {
                    let mut allocations = stored.into_allocations();
                    let mut failures = ReleaseFailures::none();
                    release_all(&mut self.device_memory, &mut allocations, &mut failures);
                    let uncertain_bytes = failures.uncertain_bytes();
                    if let Some((error, additional)) = failures.into_primary() {
                        // The Drop fallback below may still succeed, but its
                        // result is not observable, so this is reported as
                        // possibly-leaked rather than as a confirmed leak.
                        atlas_utils::error!(
                            group_id = group.value(),
                            additional_failures = additional,
                            unconfirmed_bytes = uncertain_bytes,
                            error = %error,
                            "runtime shutdown could not confirm release of every device allocation"
                        );
                    }
                }
                Err(error) => atlas_utils::error!(
                    group_id = group.value(),
                    error = %error,
                    "runtime shutdown could not drain a device weight group"
                ),
            }
        }
    }
}

/// Saturating rather than failing: a diagnostic must never become a new error
/// path.
fn elapsed_microseconds(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX)
}

/// Accumulates release failures without abandoning the remaining allocations.
///
/// `uncertain_bytes` totals the allocations whose *explicit* release failed.
/// Their `Drop` fallback may still succeed, but the runtime cannot observe
/// that, so those bytes must be treated as still held by the device.
struct ReleaseFailures {
    first: Option<BackendError>,
    additional: usize,
    uncertain_bytes: u64,
}

impl ReleaseFailures {
    const fn none() -> Self {
        Self {
            first: None,
            additional: 0,
            uncertain_bytes: 0,
        }
    }

    fn record(&mut self, error: BackendError, byte_len: u64) {
        self.uncertain_bytes = self.uncertain_bytes.saturating_add(byte_len);
        match self.first {
            None => self.first = Some(error),
            Some(_) => self.additional = self.additional.saturating_add(1),
        }
    }

    const fn uncertain_bytes(&self) -> u64 {
        self.uncertain_bytes
    }

    fn into_primary(self) -> Option<(BackendError, usize)> {
        match self.first {
            Some(error) => Some((error, self.additional)),
            None => None,
        }
    }
}

fn release_all<B: DeviceMemoryBackend>(
    device_memory: &mut B,
    allocations: &mut [OwnedDeviceAllocation<B::Allocation>],
    failures: &mut ReleaseFailures,
) {
    for owned in allocations.iter_mut() {
        let byte_len = owned.byte_len();
        match device_memory.release_device_allocation(owned.allocation_mut()) {
            Ok(()) => {}
            Err(error) => failures.record(error, byte_len),
        }
    }
}

/// Withholds bytes whose physical release could not be confirmed.
///
/// Called on every cleanup path so that a failed explicit release can never be
/// converted back into admissible logical capacity.
fn quarantine_uncertain_bytes<A: DeviceAllocation>(
    device_store: &mut DeviceStore<A>,
    group: WeightGroupId,
    uncertain_bytes: u64,
) -> Option<DeviceStoreError> {
    if uncertain_bytes == 0 {
        return None;
    }
    match device_store.quarantine_bytes(uncertain_bytes) {
        Ok(()) => {
            // The release failure itself is returned to the caller and reported
            // once at the operational boundary. This records only the capacity
            // consequence, which the propagated error does not carry.
            atlas_utils::warn!(
                group_id = group.value(),
                quarantined_bytes = uncertain_bytes,
                total_quarantined_bytes = device_store.quarantined_bytes(),
                available_bytes = device_store.available_bytes(),
                "withheld device capacity whose physical release could not be confirmed"
            );
            None
        }
        Err(error) => Some(error),
    }
}

/// Collects the primary failure together with every cleanup failure.
///
/// A cleanup failure never replaces the primary failure, and cleanup never
/// stops early: all owned resources are released, accounting is restored, and
/// the failure transition is attempted regardless of earlier cleanup errors.
struct DeviceCleanup {
    primary: RuntimeError,
    release: Option<BackendError>,
    additional_release_failures: usize,
    store: Option<DeviceStoreError>,
    residency: Option<crate::ResidencyError>,
}

impl DeviceCleanup {
    const fn new(primary: RuntimeError) -> Self {
        Self {
            primary,
            release: None,
            additional_release_failures: 0,
            store: None,
            residency: None,
        }
    }

    fn absorb(&mut self, failures: ReleaseFailures) {
        if let Some((error, additional)) = failures.into_primary() {
            self.release = Some(error);
            self.additional_release_failures = additional;
        }
    }

    fn finish(self, group: WeightGroupId) -> RuntimeError {
        if self.release.is_none() && self.store.is_none() && self.residency.is_none() {
            return self.primary;
        }
        RuntimeError::DeviceCleanup {
            group,
            detail: Box::new(DeviceCleanupFailure::new(
                Box::new(self.primary),
                self.release,
                self.additional_release_failures,
                self.store,
                self.residency,
            )),
        }
    }
}

fn fail_device_staging<B: DeviceMemoryBackend>(
    device_store: &mut DeviceStore<B::Allocation>,
    device_memory: &mut B,
    residency: &mut ResidencyManager,
    group: WeightGroupId,
    staged: StagedDeviceWeightGroup<B::Allocation>,
    primary: RuntimeError,
) -> RuntimeError {
    let mut cleanup = DeviceCleanup::new(primary);
    let mut allocations = staged.into_allocations();
    let mut failures = ReleaseFailures::none();
    release_all(device_memory, &mut allocations, &mut failures);
    // Withhold uncertain bytes before the reservation is cancelled, so they are
    // never briefly admissible.
    let uncertain_bytes = failures.uncertain_bytes();
    cleanup.absorb(failures);
    // Allocations whose explicit release failed are still live and receive
    // exactly one Drop fallback here.
    drop(allocations);
    if let Some(error) = quarantine_uncertain_bytes(device_store, group, uncertain_bytes) {
        cleanup.store = Some(error);
    }
    match device_store.cancel_reservation(group) {
        Ok(()) => {}
        Err(error) => cleanup.store = Some(error),
    }
    match residency.apply(
        group,
        ResidencyTransition::FailDevice(FailureKind::Transfer),
    ) {
        Ok(()) => {}
        Err(error) => cleanup.residency = Some(error),
    }
    cleanup.finish(group)
}

fn fail_committed_device_group<B: DeviceMemoryBackend>(
    device_store: &mut DeviceStore<B::Allocation>,
    device_memory: &mut B,
    residency: &mut ResidencyManager,
    group: WeightGroupId,
    primary: RuntimeError,
) -> RuntimeError {
    let mut cleanup = DeviceCleanup::new(primary);
    match device_store.remove_group_unchecked(group) {
        Ok(stored) => {
            let mut allocations = stored.into_allocations();
            let mut failures = ReleaseFailures::none();
            release_all(device_memory, &mut allocations, &mut failures);
            let uncertain_bytes = failures.uncertain_bytes();
            cleanup.absorb(failures);
            drop(allocations);
            if let Some(error) = quarantine_uncertain_bytes(device_store, group, uncertain_bytes) {
                cleanup.store = Some(error);
            }
        }
        Err(error) => cleanup.store = Some(error),
    }
    match residency.apply(
        group,
        ResidencyTransition::FailDevice(FailureKind::Transfer),
    ) {
        Ok(()) => {}
        Err(error) => cleanup.residency = Some(error),
    }
    cleanup.finish(group)
}

fn cancel_device_reservation_after_begin_failure<A: DeviceAllocation>(
    device_store: &mut DeviceStore<A>,
    group: WeightGroupId,
    source: crate::ResidencyError,
) -> RuntimeError {
    let primary = RuntimeError::Residency(source);
    match device_store.cancel_reservation(group) {
        Ok(()) => primary,
        Err(cleanup) => RuntimeError::DeviceCleanup {
            group,
            detail: Box::new(DeviceCleanupFailure::new(
                Box::new(primary),
                None,
                0,
                Some(cleanup),
                None,
            )),
        },
    }
}

fn fail_device_eviction(
    residency: &mut ResidencyManager,
    group: WeightGroupId,
    primary: RuntimeError,
) -> RuntimeError {
    match residency.apply(
        group,
        ResidencyTransition::FailDevice(FailureKind::Eviction),
    ) {
        Ok(()) => primary,
        Err(cleanup) => RuntimeError::DeviceCleanup {
            group,
            detail: Box::new(DeviceCleanupFailure::new(
                Box::new(primary),
                None,
                0,
                None,
                Some(cleanup),
            )),
        },
    }
}

fn build_expected_groups(
    plan: &ModelPlan,
) -> Result<BTreeMap<WeightGroupId, ExpectedWeightGroup>, RuntimeError> {
    let mut expected_groups = BTreeMap::new();
    for group_id in plan.weight_groups().map(|group| group.id()) {
        let plan_group = match plan.weight_group(group_id) {
            Some(value) => value,
            None => return Err(RuntimeError::UnknownWeightGroup { group: group_id }),
        };
        let mut tensors = Vec::with_capacity(plan_group.members().len());
        let mut tensor_ids = BTreeSet::new();
        let mut byte_len = 0_u64;
        for member in plan_group.members() {
            let tensor_id = member.tensor();
            if !tensor_ids.insert(tensor_id) {
                return Err(RuntimeError::DuplicateGroupTensor {
                    group: group_id,
                    tensor: tensor_id,
                });
            }
            let tensor = match plan.tensor(tensor_id) {
                Some(value) => value,
                None => {
                    return Err(RuntimeError::MissingPlanTensor {
                        group: group_id,
                        tensor: tensor_id,
                    });
                }
            };
            let tensor_bytes =
                match stored_byte_len(tensor.id(), tensor.shape(), tensor.stored_dtype()) {
                    Ok(value) => value,
                    Err(error) => return Err(error),
                };
            byte_len = match byte_len.checked_add(tensor_bytes) {
                Some(value) => value,
                None => {
                    return Err(RuntimeError::GroupByteLengthOverflow { group: group_id });
                }
            };
            tensors.push(ExpectedWeightTensor {
                id: tensor.id(),
                logical_name: tensor.name().to_owned(),
                byte_len: tensor_bytes,
                role: member.role(),
                stored_dtype: tensor.stored_dtype(),
                shape: tensor.shape().to_vec(),
            });
        }
        let previous = expected_groups.insert(
            group_id,
            ExpectedWeightGroup {
                tensors,
                tensor_ids,
                byte_len,
            },
        );
        if previous.is_some() {
            return Err(RuntimeError::DuplicateGroupDescriptor { group: group_id });
        }
    }
    Ok(expected_groups)
}

fn cancel_host_reservation_after_begin_failure(
    host_store: &mut HostStore,
    group: WeightGroupId,
    source: crate::ResidencyError,
) -> RuntimeError {
    let primary = RuntimeError::Residency(source);
    match host_store.cancel_reservation(group) {
        Ok(()) => primary,
        Err(cleanup) => RuntimeError::HostLoadStoreCleanup {
            group,
            primary: Box::new(primary),
            cleanup,
        },
    }
}

fn fail_host_load(
    host_store: &mut HostStore,
    residency: &mut ResidencyManager,
    group: WeightGroupId,
    reservation_active: bool,
    primary: RuntimeError,
) -> RuntimeError {
    if reservation_active {
        match host_store.cancel_reservation(group) {
            Ok(()) => {}
            Err(cleanup) => {
                return RuntimeError::HostLoadStoreCleanup {
                    group,
                    primary: Box::new(primary),
                    cleanup,
                };
            }
        }
    }
    match residency.apply(group, ResidencyTransition::FailHost(FailureKind::Load)) {
        Ok(()) => primary,
        Err(cleanup) => RuntimeError::HostLoadResidencyCleanup {
            group,
            primary: Box::new(primary),
            cleanup,
        },
    }
}

fn fail_committed_host_load(
    host_store: &mut HostStore,
    residency: &mut ResidencyManager,
    group: WeightGroupId,
    primary: RuntimeError,
) -> RuntimeError {
    match host_store.rollback_group(group) {
        Ok(()) => fail_host_load(host_store, residency, group, false, primary),
        Err(cleanup) => RuntimeError::HostLoadStoreCleanup {
            group,
            primary: Box::new(primary),
            cleanup,
        },
    }
}

fn fail_host_eviction(
    residency: &mut ResidencyManager,
    group: WeightGroupId,
    primary: RuntimeError,
) -> RuntimeError {
    match residency.apply(group, ResidencyTransition::FailHost(FailureKind::Eviction)) {
        Ok(()) => primary,
        Err(cleanup) => RuntimeError::HostEvictionResidencyCleanup {
            group,
            primary: Box::new(primary),
            cleanup,
        },
    }
}

fn stored_byte_len(
    tensor: TensorId,
    shape: &[u64],
    dtype: StoredDType,
) -> Result<u64, RuntimeError> {
    let mut elements = 1_u64;
    for dimension in shape {
        elements = match elements.checked_mul(*dimension) {
            Some(value) => value,
            None => return Err(RuntimeError::StoredByteLengthOverflow { tensor }),
        };
    }
    let bits = match elements.checked_mul(u64::from(dtype.bits_per_element())) {
        Some(value) => value,
        None => return Err(RuntimeError::StoredByteLengthOverflow { tensor }),
    };
    let whole_bytes = bits / 8;
    if bits % 8 == 0 {
        return Ok(whole_bytes);
    }
    match whole_bytes.checked_add(1) {
        Some(value) => Ok(value),
        None => Err(RuntimeError::StoredByteLengthOverflow { tensor }),
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use atlas_backends::ReferenceDeviceMemory;
    use atlas_checkpoint::CheckpointSource;
    use atlas_core::{TensorSpec, WeightGroup, WeightGroupKind, WeightGroupMember};

    use super::*;
    use crate::{ResidencyTier, TierFailure};

    fn require_ok<T, E: std::fmt::Debug>(result: Result<T, E>) -> T {
        match result {
            Ok(value) => value,
            Err(error) => panic!("unexpected error: {error:?}"),
        }
    }

    #[test]
    fn stored_byte_geometry_uses_ceil_for_sub_byte_dtypes_and_checks_overflow() {
        let tensor = TensorId::new(1);
        assert_eq!(
            require_ok(stored_byte_len(tensor, &[3], StoredDType::F4)),
            2
        );
        assert!(matches!(
            stored_byte_len(tensor, &[u64::MAX, 2], StoredDType::U8),
            Err(RuntimeError::StoredByteLengthOverflow { tensor: failed }) if failed == tensor
        ));
    }

    #[test]
    fn runtime_host_eviction_preserves_an_independent_resident_device_tier() {
        let directory = require_ok(tempfile::tempdir());
        let path = directory.path().join("one.safetensors");
        let header = br#"{"weight":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header);
        bytes.push(7);
        require_ok(fs::write(&path, bytes));
        let checkpoint = require_ok(CheckpointIndex::open(CheckpointSource::SingleFile(path)));
        let tensor = TensorId::from_name("weight");
        let group = WeightGroupId::new(9);
        let plan = require_ok(ModelPlan::new(
            "eviction-device-preservation",
            vec![TensorSpec::new(
                tensor,
                "weight",
                vec![1],
                StoredDType::U8,
                None,
            )],
            vec![WeightGroup::new(
                group,
                WeightGroupKind::Embedding,
                vec![WeightGroupMember::new(tensor, TensorRole::Weight)],
            )],
            Vec::new(),
        ));
        let mut runtime = require_ok(Runtime::new(
            plan,
            checkpoint,
            HostStoreCapacity::new(1),
            DeviceStoreCapacity::new(0),
            ReferenceDeviceMemory::new(),
        ));
        require_ok(runtime.execute_scheduler_action(SchedulerAction::EnsureHost { group }));
        require_ok(
            runtime
                .residency
                .apply(group, ResidencyTransition::BeginDeviceTransfer),
        );
        require_ok(
            runtime
                .residency
                .apply(group, ResidencyTransition::CompleteDeviceTransfer),
        );

        require_ok(runtime.evict_host_group(group));

        let state = match runtime.residency_state(group) {
            Some(value) => value,
            None => panic!("residency group missing"),
        };
        assert_eq!(state.host(), TierState::Absent);
        assert_eq!(state.device(), TierState::Resident);
        assert_ne!(
            state.device(),
            TierState::Failed(TierFailure::new(
                ResidencyTier::Device,
                FailureKind::Eviction,
            ))
        );
    }

    #[test]
    fn resident_state_without_complete_buffers_is_a_typed_invariant_failure() {
        let directory = require_ok(tempfile::tempdir());
        let path = directory.path().join("one.safetensors");
        let header = br#"{"weight":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header);
        bytes.push(7);
        require_ok(fs::write(&path, bytes));
        let checkpoint = require_ok(CheckpointIndex::open(CheckpointSource::SingleFile(path)));
        let tensor = TensorId::from_name("weight");
        let group = WeightGroupId::new(10);
        let plan = require_ok(ModelPlan::new(
            "resident-store-mismatch",
            vec![TensorSpec::new(
                tensor,
                "weight",
                vec![1],
                StoredDType::U8,
                None,
            )],
            vec![WeightGroup::new(
                group,
                WeightGroupKind::Embedding,
                vec![WeightGroupMember::new(tensor, TensorRole::Weight)],
            )],
            Vec::new(),
        ));
        let mut runtime = require_ok(Runtime::new(
            plan,
            checkpoint,
            HostStoreCapacity::new(1),
            DeviceStoreCapacity::new(0),
            ReferenceDeviceMemory::new(),
        ));
        require_ok(
            runtime
                .residency
                .apply(group, ResidencyTransition::BeginHostLoad),
        );
        require_ok(
            runtime
                .residency
                .apply(group, ResidencyTransition::CompleteHostLoad),
        );

        assert!(matches!(
            runtime.execute_scheduler_action(SchedulerAction::EnsureHost { group }),
            Err(RuntimeError::HostStoreResidencyMismatch {
                group: failed_group,
                host: TierState::Resident,
                store_present: false,
            }) if failed_group == group
        ));
    }

    #[test]
    fn absent_state_with_owned_buffers_is_a_typed_invariant_failure() {
        let directory = require_ok(tempfile::tempdir());
        let path = directory.path().join("one.safetensors");
        let header = br#"{"weight":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header);
        bytes.push(7);
        require_ok(fs::write(&path, bytes));
        let checkpoint = require_ok(CheckpointIndex::open(CheckpointSource::SingleFile(path)));
        let tensor = TensorId::from_name("weight");
        let group = WeightGroupId::new(11);
        let plan = require_ok(ModelPlan::new(
            "absent-store-mismatch",
            vec![TensorSpec::new(
                tensor,
                "weight",
                vec![1],
                StoredDType::U8,
                None,
            )],
            vec![WeightGroup::new(
                group,
                WeightGroupKind::Embedding,
                vec![WeightGroupMember::new(tensor, TensorRole::Weight)],
            )],
            Vec::new(),
        ));
        let mut runtime = require_ok(Runtime::new(
            plan,
            checkpoint,
            HostStoreCapacity::new(1),
            DeviceStoreCapacity::new(0),
            ReferenceDeviceMemory::new(),
        ));
        require_ok(runtime.execute_scheduler_action(SchedulerAction::EnsureHost { group }));
        require_ok(
            runtime
                .residency
                .apply(group, ResidencyTransition::BeginHostEviction),
        );
        require_ok(
            runtime
                .residency
                .apply(group, ResidencyTransition::CompleteHostEviction),
        );

        assert!(matches!(
            runtime.execute_scheduler_action(SchedulerAction::EnsureHost { group }),
            Err(RuntimeError::HostStoreResidencyMismatch {
                group: failed_group,
                host: TierState::Absent,
                store_present: true,
            }) if failed_group == group
        ));
    }

    #[test]
    fn eviction_with_missing_buffers_fails_the_active_eviction() {
        let directory = require_ok(tempfile::tempdir());
        let path = directory.path().join("one.safetensors");
        let header = br#"{"weight":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header);
        bytes.push(7);
        require_ok(fs::write(&path, bytes));
        let checkpoint = require_ok(CheckpointIndex::open(CheckpointSource::SingleFile(path)));
        let tensor = TensorId::from_name("weight");
        let group = WeightGroupId::new(12);
        let plan = require_ok(ModelPlan::new(
            "eviction-missing-buffer",
            vec![TensorSpec::new(
                tensor,
                "weight",
                vec![1],
                StoredDType::U8,
                None,
            )],
            vec![WeightGroup::new(
                group,
                WeightGroupKind::Embedding,
                vec![WeightGroupMember::new(tensor, TensorRole::Weight)],
            )],
            Vec::new(),
        ));
        let mut runtime = require_ok(Runtime::new(
            plan,
            checkpoint,
            HostStoreCapacity::new(1),
            DeviceStoreCapacity::new(0),
            ReferenceDeviceMemory::new(),
        ));
        require_ok(
            runtime
                .residency
                .apply(group, ResidencyTransition::BeginHostLoad),
        );
        require_ok(
            runtime
                .residency
                .apply(group, ResidencyTransition::CompleteHostLoad),
        );

        assert!(matches!(
            runtime.evict_host_group(group),
            Err(RuntimeError::HostStore {
                source: crate::HostStoreError::MissingGroup { group: failed_group },
                ..
            }) if failed_group == group
        ));
        assert!(matches!(
            runtime.residency_state(group).map(ResidencyState::host),
            Some(TierState::Failed(failure))
                if failure == TierFailure::new(ResidencyTier::Host, FailureKind::Eviction)
        ));
    }
}

#[cfg(test)]
mod device_invariant_tests {
    use std::fs;

    use atlas_backends::{
        DeviceMemoryOperation, DeviceMemoryOutcome, ReferenceDeviceMemory, ReferenceFaultPlan,
        ReferenceMemoryProbe, ReleaseKind,
    };
    use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
    use atlas_core::{
        ModelPlan, StoredDType, TensorId, TensorRole, TensorSpec, WeightGroup, WeightGroupId,
        WeightGroupKind, WeightGroupMember,
    };

    use super::*;
    use crate::{DeviceStoreCapacity, HostStoreCapacity, SchedulerAction};

    fn require_ok<T, E: std::fmt::Debug>(result: Result<T, E>) -> T {
        match result {
            Ok(value) => value,
            Err(error) => panic!("unexpected error: {error:?}"),
        }
    }

    /// Every completed release, in order, with how it was performed.
    ///
    /// Counting the kind matters: a `Drop` fallback also completes a release,
    /// so a test that only counted releases would not notice the disappearance
    /// of explicit cleanup.
    fn explicit_release_kinds(probe: &ReferenceMemoryProbe) -> Vec<ReleaseKind> {
        let events = require_ok(probe.events());
        events
            .iter()
            .filter(|event| {
                event.operation() == DeviceMemoryOperation::Release
                    && event.outcome() == DeviceMemoryOutcome::Completed
            })
            .filter_map(atlas_backends::DeviceMemoryEvent::release_kind)
            .collect()
    }

    fn runtime_fixture(
        group: WeightGroupId,
    ) -> (tempfile::TempDir, Runtime<ReferenceDeviceMemory>) {
        faulted_runtime_fixture(group, ReferenceFaultPlan::new())
    }

    fn faulted_runtime_fixture(
        group: WeightGroupId,
        faults: ReferenceFaultPlan,
    ) -> (tempfile::TempDir, Runtime<ReferenceDeviceMemory>) {
        let directory = require_ok(tempfile::tempdir());
        let path = directory.path().join("one.safetensors");
        let header = br#"{"weight":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header);
        bytes.push(7);
        require_ok(fs::write(&path, bytes));
        let checkpoint = require_ok(CheckpointIndex::open(CheckpointSource::SingleFile(path)));
        let tensor = TensorId::from_name("weight");
        let plan = require_ok(ModelPlan::new(
            "device-invariants",
            vec![TensorSpec::new(
                tensor,
                "weight",
                vec![1],
                StoredDType::U8,
                None,
            )],
            vec![WeightGroup::new(
                group,
                WeightGroupKind::Embedding,
                vec![WeightGroupMember::new(tensor, TensorRole::Weight)],
            )],
            Vec::new(),
        ));
        let runtime = require_ok(Runtime::new(
            plan,
            checkpoint,
            HostStoreCapacity::new(1),
            DeviceStoreCapacity::new(1),
            ReferenceDeviceMemory::with_fault_plan(faults),
        ));
        (directory, runtime)
    }

    #[test]
    fn ensure_device_detects_device_store_residency_disagreement_both_directions() {
        let group = WeightGroupId::new(70);
        let (_directory, mut runtime) = runtime_fixture(group);
        require_ok(runtime.execute_scheduler_action(SchedulerAction::EnsureHost { group }));

        require_ok(
            runtime
                .residency
                .apply(group, ResidencyTransition::BeginDeviceTransfer),
        );
        require_ok(
            runtime
                .residency
                .apply(group, ResidencyTransition::CompleteDeviceTransfer),
        );
        assert!(matches!(
            runtime.execute_scheduler_action(SchedulerAction::EnsureDevice { group }),
            Err(RuntimeError::DeviceStoreResidencyMismatch {
                group: failed,
                device: TierState::Resident,
                store_present: false,
            }) if failed == group
        ));

        let group = WeightGroupId::new(71);
        let (_directory, mut runtime) = runtime_fixture(group);
        require_ok(runtime.execute_scheduler_action(SchedulerAction::EnsureHost { group }));
        require_ok(runtime.execute_scheduler_action(SchedulerAction::EnsureDevice { group }));
        require_ok(
            runtime
                .residency
                .apply(group, ResidencyTransition::BeginDeviceEviction),
        );
        require_ok(
            runtime
                .residency
                .apply(group, ResidencyTransition::CompleteDeviceEviction),
        );
        assert!(matches!(
            runtime.execute_scheduler_action(SchedulerAction::EnsureDevice { group }),
            Err(RuntimeError::DeviceStoreResidencyMismatch {
                group: failed,
                device: TierState::Absent,
                store_present: true,
            }) if failed == group
        ));
    }

    #[test]
    fn ensure_device_detects_host_store_residency_disagreement_both_directions() {
        let group = WeightGroupId::new(72);
        let (_directory, mut runtime) = runtime_fixture(group);
        require_ok(
            runtime
                .residency
                .apply(group, ResidencyTransition::BeginHostLoad),
        );
        require_ok(
            runtime
                .residency
                .apply(group, ResidencyTransition::CompleteHostLoad),
        );
        assert!(matches!(
            runtime.execute_scheduler_action(SchedulerAction::EnsureDevice { group }),
            Err(RuntimeError::HostStoreResidencyMismatch {
                group: failed,
                host: TierState::Resident,
                store_present: false,
            }) if failed == group
        ));

        let group = WeightGroupId::new(73);
        let (_directory, mut runtime) = runtime_fixture(group);
        require_ok(runtime.execute_scheduler_action(SchedulerAction::EnsureHost { group }));
        require_ok(
            runtime
                .residency
                .apply(group, ResidencyTransition::BeginHostEviction),
        );
        require_ok(
            runtime
                .residency
                .apply(group, ResidencyTransition::CompleteHostEviction),
        );
        assert!(matches!(
            runtime.execute_scheduler_action(SchedulerAction::EnsureDevice { group }),
            Err(RuntimeError::HostStoreResidencyMismatch {
                group: failed,
                host: TierState::Absent,
                store_present: true,
            }) if failed == group
        ));
    }

    #[test]
    fn commit_failure_returns_staged_ownership_for_cleanup() {
        let group = WeightGroupId::new(75);
        let (_directory, mut runtime) = runtime_fixture(group);
        require_ok(runtime.execute_scheduler_action(SchedulerAction::EnsureHost { group }));
        let probe = runtime.device_memory.probe();
        require_ok(runtime.device_store.reserve_group(group, 1));
        require_ok(
            runtime
                .residency
                .apply(group, ResidencyTransition::BeginDeviceTransfer),
        );
        let mut staged = StagedDeviceWeightGroup::new(group);
        let allocation = require_ok(runtime.device_memory.allocate_device_bytes(1));
        staged.push_allocation(allocation, 1);
        let primary = RuntimeError::DeviceStore {
            group,
            source: DeviceStoreError::GroupHasNoAllocations { group },
        };

        let error = fail_device_staging(
            &mut runtime.device_store,
            &mut runtime.device_memory,
            &mut runtime.residency,
            group,
            staged,
            primary,
        );

        assert!(matches!(
            error,
            RuntimeError::DeviceStore {
                source: DeviceStoreError::GroupHasNoAllocations { .. },
                ..
            }
        ));
        assert!(runtime.device_store.group(group).is_none());
        assert_eq!(runtime.device_store.reserved_bytes(), 0);
        assert_eq!(runtime.device_store.reservation_group(), None);
        assert!(matches!(
            runtime.residency_state(group).map(ResidencyState::device),
            Some(TierState::Failed(_))
        ));
        assert_eq!(explicit_release_kinds(&probe), vec![ReleaseKind::Explicit]);
        assert!(runtime.host_store().group(group).is_some());
    }

    #[test]
    fn completion_transition_failure_removes_committed_group_and_releases_allocations() {
        let group = WeightGroupId::new(76);
        let (_directory, mut runtime) = runtime_fixture(group);
        require_ok(runtime.execute_scheduler_action(SchedulerAction::EnsureHost { group }));
        require_ok(runtime.execute_scheduler_action(SchedulerAction::EnsureDevice { group }));
        let probe = runtime.device_memory.probe();
        assert_eq!(runtime.device_store.resident_bytes(), 1);
        let primary = RuntimeError::Residency(crate::ResidencyError::UnknownGroup { group });

        let error = fail_committed_device_group(
            &mut runtime.device_store,
            &mut runtime.device_memory,
            &mut runtime.residency,
            group,
            primary,
        );

        match error {
            RuntimeError::DeviceCleanup {
                group: failed,
                detail,
            } => {
                assert_eq!(failed, group);
                assert!(matches!(detail.primary(), RuntimeError::Residency(_)));
                assert!(detail.residency().is_some());
                assert!(detail.release().is_none());
                assert!(detail.store().is_none());
                assert_eq!(detail.additional_release_failures(), 0);
            }
            other => panic!("expected a composite cleanup failure, got {other:?}"),
        }
        assert!(runtime.device_store.group(group).is_none());
        assert_eq!(runtime.device_store.resident_bytes(), 0);
        assert_eq!(explicit_release_kinds(&probe), vec![ReleaseKind::Explicit]);
    }

    #[test]
    fn completion_transition_release_failure_quarantines_committed_capacity() {
        let group = WeightGroupId::new(79);
        let (_directory, mut runtime) =
            faulted_runtime_fixture(group, ReferenceFaultPlan::new().fail_release_on_call(1));
        require_ok(runtime.execute_scheduler_action(SchedulerAction::EnsureHost { group }));
        require_ok(runtime.execute_scheduler_action(SchedulerAction::EnsureDevice { group }));
        let probe = runtime.device_memory.probe();
        assert_eq!(runtime.device_store.resident_bytes(), 1);
        assert_eq!(runtime.device_store.quarantined_bytes(), 0);
        let primary = RuntimeError::Residency(crate::ResidencyError::UnknownGroup { group });

        let error = fail_committed_device_group(
            &mut runtime.device_store,
            &mut runtime.device_memory,
            &mut runtime.residency,
            group,
            primary,
        );

        match error {
            RuntimeError::DeviceCleanup { detail, .. } => {
                assert!(matches!(detail.primary(), RuntimeError::Residency(_)));
                assert!(matches!(
                    detail.release(),
                    Some(atlas_backends::BackendError::ReferenceMemoryFault {
                        operation: DeviceMemoryOperation::Release,
                        call: 1,
                    })
                ));
            }
            other => panic!("expected a composite cleanup failure, got {other:?}"),
        }
        assert!(runtime.device_store.group(group).is_none());
        assert_eq!(runtime.device_store.resident_bytes(), 0);
        assert_eq!(runtime.device_store.quarantined_bytes(), 1);
        assert_eq!(runtime.device_store.available_bytes(), 0);
        assert_eq!(
            explicit_release_kinds(&probe),
            vec![ReleaseKind::DropFallback]
        );
        assert!(runtime.host_store().group(group).is_some());
    }

    #[test]
    fn device_recovery_rejects_active_reservation() {
        let group = WeightGroupId::new(77);
        let (_directory, mut runtime) = runtime_fixture(group);
        require_ok(runtime.execute_scheduler_action(SchedulerAction::EnsureHost { group }));
        require_ok(
            runtime
                .residency
                .apply(group, ResidencyTransition::BeginDeviceTransfer),
        );
        require_ok(runtime.residency.apply(
            group,
            ResidencyTransition::FailDevice(FailureKind::Transfer),
        ));
        require_ok(runtime.device_store.reserve_group(group, 1));

        assert!(matches!(
            runtime.recover_device_group(group),
            Err(RuntimeError::DeviceRecoveryStoreMismatch {
                group: failed,
                store_present: false,
                reservation_group: Some(reserved),
            }) if failed == group && reserved == group
        ));
    }

    #[test]
    fn device_recovery_rejects_committed_buffers() {
        let group = WeightGroupId::new(78);
        let (_directory, mut runtime) = runtime_fixture(group);
        require_ok(runtime.execute_scheduler_action(SchedulerAction::EnsureHost { group }));
        require_ok(runtime.execute_scheduler_action(SchedulerAction::EnsureDevice { group }));
        require_ok(
            runtime
                .residency
                .apply(group, ResidencyTransition::BeginDeviceEviction),
        );
        require_ok(runtime.residency.apply(
            group,
            ResidencyTransition::FailDevice(FailureKind::Eviction),
        ));

        assert!(matches!(
            runtime.recover_device_group(group),
            Err(RuntimeError::DeviceRecoveryStoreMismatch {
                group: failed,
                store_present: true,
                reservation_group: None,
            }) if failed == group
        ));
    }

    #[test]
    fn host_eviction_is_rejected_during_device_loading() {
        let group = WeightGroupId::new(74);
        let (_directory, mut runtime) = runtime_fixture(group);
        require_ok(runtime.execute_scheduler_action(SchedulerAction::EnsureHost { group }));
        require_ok(
            runtime
                .residency
                .apply(group, ResidencyTransition::BeginDeviceTransfer),
        );

        assert!(matches!(
            runtime.evict_host_group(group),
            Err(RuntimeError::Residency(
                crate::ResidencyError::IllegalTransition { .. }
            ))
        ));
        assert!(runtime.host_store().group(group).is_some());
        assert_eq!(
            runtime.residency_state(group).map(ResidencyState::host),
            Some(TierState::Resident)
        );
    }
}

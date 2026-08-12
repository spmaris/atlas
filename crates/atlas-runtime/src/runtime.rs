use std::collections::{BTreeMap, BTreeSet};

use atlas_checkpoint::{CheckpointIndex, IndexedTensor};
use atlas_core::{ModelPlan, StoredDType, TensorId, WeightGroupId};

use crate::{
    FailureKind, HostStore, HostStoreCapacity, HostTensorBuffer, ResidencyManager, ResidencyState,
    ResidencyTransition, RoutingDecision, RuntimeError, Scheduler, SchedulerAction, TierState,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SchedulerActionOutcome {
    HostLoaded { group: WeightGroupId, bytes: u64 },
    HostCacheHit { group: WeightGroupId, bytes: u64 },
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

struct ExpectedHostTensor {
    id: TensorId,
    logical_name: String,
    byte_len: u64,
}

struct ExpectedHostGroup {
    tensors: Vec<ExpectedHostTensor>,
    tensor_ids: BTreeSet<TensorId>,
    byte_len: u64,
}

pub struct Runtime {
    plan: ModelPlan,
    checkpoint: CheckpointIndex,
    residency: ResidencyManager,
    host_store: HostStore,
    expected_host_groups: BTreeMap<WeightGroupId, ExpectedHostGroup>,
}

impl Runtime {
    pub fn new(
        plan: ModelPlan,
        checkpoint: CheckpointIndex,
        host_store_capacity: HostStoreCapacity,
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
        let expected_host_groups = match build_expected_host_groups(&plan) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let residency = ResidencyManager::new(plan.weight_groups().map(|group| group.id()));
        Ok(Self {
            plan,
            checkpoint,
            residency,
            host_store: HostStore::new(host_store_capacity),
            expected_host_groups,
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
            SchedulerAction::EnsureDevice { .. } | SchedulerAction::Execute { .. } => {
                Err(RuntimeError::UnsupportedAction { action })
            }
        }
    }

    pub fn evict_host_group(
        &mut self,
        group: WeightGroupId,
    ) -> Result<HostEvictionOutcome, RuntimeError> {
        let expected = match self.expected_host_groups.get(&group) {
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

    pub fn recover_host_group(&mut self, group: WeightGroupId) -> Result<(), RuntimeError> {
        if !self.expected_host_groups.contains_key(&group) {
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
        let expected = match self.expected_host_groups.get(&group) {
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
                shard_id = payload.shard_id().value(),
                requested_bytes = tensor.byte_len,
                read_bytes = payload.byte_len(),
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
}

fn build_expected_host_groups(
    plan: &ModelPlan,
) -> Result<BTreeMap<WeightGroupId, ExpectedHostGroup>, RuntimeError> {
    let mut expected_groups = BTreeMap::new();
    for group_id in plan.weight_groups().map(|group| group.id()) {
        let plan_group = match plan.weight_group(group_id) {
            Some(value) => value,
            None => return Err(RuntimeError::UnknownWeightGroup { group: group_id }),
        };
        let mut tensors = Vec::with_capacity(plan_group.tensors().len());
        let mut tensor_ids = BTreeSet::new();
        let mut byte_len = 0_u64;
        for tensor_id in plan_group.tensors() {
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
                    return Err(RuntimeError::HostGroupByteLengthOverflow { group: group_id });
                }
            };
            tensors.push(ExpectedHostTensor {
                id: tensor.id(),
                logical_name: tensor.name().to_owned(),
                byte_len: tensor_bytes,
            });
        }
        let previous = expected_groups.insert(
            group_id,
            ExpectedHostGroup {
                tensors,
                tensor_ids,
                byte_len,
            },
        );
        if previous.is_some() {
            return Err(RuntimeError::DuplicateHostGroupDescriptor { group: group_id });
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

    use atlas_checkpoint::CheckpointSource;
    use atlas_core::{TensorRole, TensorSpec, WeightGroup, WeightGroupKind, WeightGroupMember};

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
        let mut runtime = require_ok(Runtime::new(plan, checkpoint, HostStoreCapacity::new(1)));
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
        let mut runtime = require_ok(Runtime::new(plan, checkpoint, HostStoreCapacity::new(1)));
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
        let mut runtime = require_ok(Runtime::new(plan, checkpoint, HostStoreCapacity::new(1)));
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
        let mut runtime = require_ok(Runtime::new(plan, checkpoint, HostStoreCapacity::new(1)));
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

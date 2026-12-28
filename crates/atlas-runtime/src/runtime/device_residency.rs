use super::device_spares::obtain_device_allocation;
use super::*;

impl<B: DeviceMemoryBackend> Runtime<B> {
    /// Stages a complete host-resident weight group onto the device.
    ///
    /// Preflight runs in a fixed order so that device capacity pressure never
    /// touches residency state or the backend: device agreement, validated
    /// cache hit, host agreement, complete host source, capacity reservation,
    /// and only then `BeginDeviceTransfer`.
    pub(super) fn ensure_device_group_once(
        &mut self,
        group: WeightGroupId,
        operation_index: usize,
        execution: atlas_core::ExecutionContext,
        measurements: &mut crate::PreparationMeasurements,
    ) -> Result<SchedulerActionOutcome, RuntimeError> {
        let started = Instant::now();
        let backend_kind = self.device_memory.device().backend().name();
        let device_ordinal = self.device_memory.device().ordinal();
        let expected = match self.weights.expected_groups.get(&group) {
            Some(value) => value,
            None => return Err(RuntimeError::UnknownWeightGroup { group }),
        };
        let state = match self.weights.residency.state(group) {
            Some(value) => value,
            None => return Err(RuntimeError::UnknownWeightGroup { group }),
        };
        let device_present = self.weights.device_store.group(group).is_some();
        match (state.device(), device_present) {
            (TierState::Resident, true) => {
                match self.weights.device_store.validate_complete_group(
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
                tracing::debug!(
                    execution_trace_id = execution.execution_trace_id().value(),
                    token_position = execution.token_position().value(),
                    token_id = execution.token_id().value(),
                    operation_index,
                    group_id = group.value(),
                    transferred_bytes = 0_u64,
                    resident_bytes = self.weights.device_store.resident_bytes(),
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
        let host_present = self.weights.host_store.group(group).is_some();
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
        match self.weights.host_store.validate_complete_group(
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
        tracing::info!(
            execution_trace_id = execution.execution_trace_id().value(),
            token_position = execution.token_position().value(),
            token_id = execution.token_id().value(),
            operation_index,
            group_id = group.value(),
            requested_bytes = expected.byte_len,
            tensor_count = expected.tensors.len(),
            available_bytes = self.weights.device_store.available_bytes(),
            cache_result = "miss",
            backend_kind = backend_kind,
            device_ordinal = device_ordinal,
            "device weight-group cache miss"
        );
        // Capacity refusal is ordinary backpressure: it happens before any
        // residency transition and before any backend call, so the device tier
        // stays Absent and the caller may evict and retry.
        match self
            .weights
            .device_store
            .reserve_group(group, expected.byte_len)
        {
            Ok(()) => {}
            Err(DeviceStoreError::CapacityExceeded { .. }) => {
                tracing::info!(
                    execution_trace_id = execution.execution_trace_id().value(),
                    token_position = execution.token_position().value(),
                    token_id = execution.token_id().value(),
                    operation_index,
                    group_id = group.value(),
                    capacity_result = "refused",
                    requested_bytes = expected.byte_len,
                    available_bytes = self.weights.device_store.available_bytes(),
                    backend_kind = backend_kind,
                    device_ordinal = device_ordinal,
                    elapsed_microseconds = elapsed_microseconds(started),
                    "device weight-group capacity refused"
                );
                return Err(RuntimeError::InsufficientDeviceCapacity {
                    group,
                    required: expected.byte_len,
                    available: self.weights.device_store.available_bytes(),
                });
            }
            Err(source) => return Err(RuntimeError::DeviceStore { group, source }),
        }
        match self
            .weights
            .residency
            .apply(group, ResidencyTransition::BeginDeviceTransfer)
        {
            Ok(()) => {}
            Err(source) => {
                return Err(cancel_device_reservation_after_begin_failure(
                    &mut self.weights.device_store,
                    group,
                    source,
                ));
            }
        }
        // In a token window earlier launches may be unfinished. The copies run
        // beside them: these allocations are new or spares of victims that
        // `wait_before_reuse` has cleared. Only later launches are ordered
        // after the copies, once for the whole group.
        let idle = self.token_deferral_open();
        #[cfg(test)]
        {
            self.stage_sync.idle_groups += u64::from(idle);
        }
        let device_id = self.device_memory.device().id();
        let mut staged = StagedDeviceWeightGroup::new(group);
        for tensor in &expected.tensors {
            let bytes = match self.weights.host_store.tensor(group, tensor.id) {
                Some(value) => value.bytes(),
                None => {
                    let primary = RuntimeError::MissingHostTensor {
                        group,
                        tensor: tensor.id,
                    };
                    return Err(fail_device_staging(
                        &mut self.weights.device_store,
                        &mut self.device_memory,
                        &mut self.weights.residency,
                        group,
                        staged,
                        primary,
                    ));
                }
            };
            let allocation_started = Instant::now();
            // A spare still holds its previous group's bytes, so it is taken
            // only when the copy below overwrites its full length.
            let reusable = u64::try_from(bytes.len()).is_ok_and(|len| len == tensor.byte_len);
            let allocation_result = obtain_device_allocation(
                &mut self.device_memory,
                &mut self.weights.device_store,
                group,
                tensor.id,
                tensor.byte_len,
                reusable,
            );
            crate::observability::add_elapsed(
                &mut measurements.device_allocation_nanoseconds,
                allocation_started,
                &mut measurements.measurement_saturated,
            );
            let mut allocation = match allocation_result {
                Ok(value) => value,
                Err(primary) => {
                    return Err(fail_device_staging(
                        &mut self.weights.device_store,
                        &mut self.device_memory,
                        &mut self.weights.residency,
                        group,
                        staged,
                        primary,
                    ));
                }
            };
            crate::observability::add(
                &mut measurements.h2d_bytes_attempted,
                tensor.byte_len,
                &mut measurements.measurement_saturated,
            );
            let copy_started = Instant::now();
            let copy_result = if idle {
                self.device_memory
                    .populate_idle_allocation_from_host(&mut allocation, 0, bytes)
            } else {
                self.device_memory
                    .populate_device_allocation_from_host(&mut allocation, 0, bytes)
            };
            crate::observability::add_elapsed(
                &mut measurements.h2d_copy_nanoseconds,
                copy_started,
                &mut measurements.measurement_saturated,
            );
            match copy_result {
                Ok(()) => {}
                Err(source) => {
                    crate::observability::add(
                        &mut measurements.h2d_bytes_uncertain,
                        tensor.byte_len,
                        &mut measurements.measurement_saturated,
                    );
                    let primary = RuntimeError::DeviceTransfer {
                        group,
                        tensor: tensor.id,
                        source,
                    };
                    // Hand the in-flight allocation to staging first so a single
                    // cleanup path owns every allocation this group created.
                    staged.push_allocation(allocation, tensor.byte_len);
                    return Err(fail_device_staging(
                        &mut self.weights.device_store,
                        &mut self.device_memory,
                        &mut self.weights.residency,
                        group,
                        staged,
                        primary,
                    ));
                }
            }
            crate::observability::add(
                &mut measurements.h2d_bytes,
                tensor.byte_len,
                &mut measurements.measurement_saturated,
            );
            // One allocation per tensor is the current staging strategy only.
            // The span is allocation-relative, so a later strategy may place
            // several tensors in one allocation without changing the store.
            let allocation_index = staged.push_allocation(allocation, tensor.byte_len);
            tracing::debug!(
                execution_trace_id = execution.execution_trace_id().value(),
                token_position = execution.token_position().value(),
                token_id = execution.token_id().value(),
                operation_index,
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
        let synchronization_started = Instant::now();
        let synchronization_result = if idle {
            self.device_memory.order_launches_after_copies()
        } else {
            self.device_memory.wait()
        };
        crate::observability::add_time(
            &mut measurements.synchronization_nanoseconds,
            synchronization_started.elapsed().as_nanos(),
            &mut measurements.measurement_saturated,
        );
        match synchronization_result {
            Ok(()) => {}
            Err(source) => {
                let primary = RuntimeError::DeviceSynchronize { group, source };
                return Err(fail_device_staging(
                    &mut self.weights.device_store,
                    &mut self.device_memory,
                    &mut self.weights.residency,
                    group,
                    staged,
                    primary,
                ));
            }
        }
        match self.weights.device_store.commit_group(
            group,
            &expected.tensor_ids,
            expected.byte_len,
            staged,
        ) {
            Ok(()) => {}
            Err(failure) => {
                let (source, recovered) = failure.into_parts();
                let primary = RuntimeError::DeviceStore { group, source };
                return Err(fail_device_staging(
                    &mut self.weights.device_store,
                    &mut self.device_memory,
                    &mut self.weights.residency,
                    group,
                    recovered,
                    primary,
                ));
            }
        }
        match self.weights.device_store.validate_complete_group(
            group,
            &expected.tensor_ids,
            expected.byte_len,
        ) {
            Ok(()) => {}
            Err(source) => {
                let primary = RuntimeError::DeviceStore { group, source };
                return Err(fail_committed_device_group(
                    &mut self.weights.device_store,
                    &mut self.device_memory,
                    &mut self.weights.residency,
                    group,
                    primary,
                ));
            }
        }
        match self
            .weights
            .residency
            .apply(group, ResidencyTransition::CompleteDeviceTransfer)
        {
            Ok(()) => {
                tracing::info!(
                    execution_trace_id = execution.execution_trace_id().value(),
                    token_position = execution.token_position().value(),
                    token_id = execution.token_id().value(),
                    operation_index,
                    group_id = group.value(),
                    transferred_bytes = expected.byte_len,
                    resident_bytes = self.weights.device_store.resident_bytes(),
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
                    &mut self.weights.device_store,
                    &mut self.device_memory,
                    &mut self.weights.residency,
                    group,
                    primary,
                ))
            }
        }
    }
}

pub(super) fn fail_device_staging<B: DeviceMemoryBackend>(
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

pub(super) fn fail_committed_device_group<B: DeviceMemoryBackend>(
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

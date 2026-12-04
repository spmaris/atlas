use super::*;

impl<B: DeviceMemoryBackend> Runtime<B> {
    pub(super) fn ensure_host_group(
        &mut self,
        group: WeightGroupId,
        operation_index: usize,
        execution: atlas_core::ExecutionContext,
    ) -> Result<SchedulerActionOutcome, RuntimeError> {
        self.ensure_host_group_measured(
            group,
            operation_index,
            execution,
            &mut crate::PreparationMeasurements::default(),
        )
    }

    pub(super) fn ensure_host_group_once(
        &mut self,
        group: WeightGroupId,
        operation_index: usize,
        execution: atlas_core::ExecutionContext,
        measurements: &mut crate::PreparationMeasurements,
    ) -> Result<SchedulerActionOutcome, RuntimeError> {
        let expected = match self.weights.expected_groups.get(&group) {
            Some(value) => value,
            None => return Err(RuntimeError::UnknownWeightGroup { group }),
        };
        let state = match self.weights.residency.state(group) {
            Some(value) => value,
            None => return Err(RuntimeError::UnknownWeightGroup { group }),
        };
        let store_present = self.weights.host_store.group(group).is_some();
        match (state.host(), store_present) {
            (TierState::Resident, true) => {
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
        tracing::info!(
            execution_trace_id = execution.execution_trace_id().value(),
            token_position = execution.token_position().value(),
            token_id = execution.token_id().value(),
            operation_index,
            group_id = group.value(),
            bytes = expected.byte_len,
            tensor_count = expected.tensors.len(),
            available_bytes = self.weights.host_store.available_bytes(),
            cache_result = "miss",
            "host weight-group cache miss"
        );
        match self
            .weights
            .host_store
            .reserve_group(group, expected.byte_len)
        {
            Ok(()) => {}
            Err(crate::HostStoreError::CapacityExceeded { .. }) => {
                return Err(RuntimeError::InsufficientHostCapacity {
                    group,
                    required: expected.byte_len,
                    available: self.weights.host_store.available_bytes(),
                });
            }
            Err(source) => {
                return Err(RuntimeError::HostStore { group, source });
            }
        }
        match self
            .weights
            .residency
            .apply(group, ResidencyTransition::BeginHostLoad)
        {
            Ok(()) => {}
            Err(source) => {
                return Err(cancel_host_reservation_after_begin_failure(
                    &mut self.weights.host_store,
                    group,
                    source,
                ));
            }
        }
        tracing::info!(
            execution_trace_id = execution.execution_trace_id().value(),
            token_position = execution.token_position().value(),
            token_id = execution.token_id().value(),
            operation_index,
            group_id = group.value(),
            bytes = expected.byte_len,
            tensor_count = expected.tensors.len(),
            "starting host weight-group load"
        );
        let mut buffers = Vec::with_capacity(expected.tensors.len());
        let mut prefetched = self.payload_prefetch.take_group(group);
        for tensor in &expected.tensors {
            tracing::debug!(
                execution_trace_id = execution.execution_trace_id().value(),
                token_position = execution.token_position().value(),
                token_id = execution.token_id().value(),
                operation_index,
                group_id = group.value(),
                tensor_id = tensor.id.value(),
                tensor = tensor.logical_name,
                requested_bytes = tensor.byte_len,
                "loading host tensor payload"
            );
            crate::observability::add(
                &mut measurements.checkpoint_bytes_attempted,
                tensor.byte_len,
                &mut measurements.measurement_saturated,
            );
            // A payload read ahead concurrently carries the exact result the
            // read below would produce; absent entries are read here.
            let read = match prefetched.pop_front().flatten() {
                Some(value) => value,
                None => {
                    let wait_started = Instant::now();
                    let recycled = self.payload_pool.take(tensor.byte_len);
                    let serial = self.checkpoint.read_tensor_payload_exact_into(
                        &tensor.logical_name,
                        tensor.byte_len,
                        recycled,
                    );
                    crate::observability::add_elapsed(
                        &mut measurements.payload_wait_nanoseconds,
                        wait_started,
                        &mut measurements.measurement_saturated,
                    );
                    serial
                }
            };
            let payload = match read {
                Ok((value, timing)) => {
                    crate::observability::add_time(
                        &mut measurements.payload_allocation_nanoseconds,
                        timing.allocation_nanoseconds,
                        &mut measurements.measurement_saturated,
                    );
                    crate::observability::add_time(
                        &mut measurements.payload_read_nanoseconds,
                        timing.read_nanoseconds,
                        &mut measurements.measurement_saturated,
                    );
                    value
                }
                Err(source) => {
                    match &source {
                        atlas_checkpoint::CheckpointError::PayloadRead { read, .. }
                        | atlas_checkpoint::CheckpointError::PayloadShortRead { read, .. } => {
                            crate::observability::add(
                                &mut measurements.checkpoint_bytes,
                                *read,
                                &mut measurements.measurement_saturated,
                            )
                        }
                        _ => {}
                    }
                    let primary = RuntimeError::Checkpoint {
                        group,
                        tensor: tensor.id,
                        source,
                    };
                    return Err(fail_host_load(
                        &mut self.weights.host_store,
                        &mut self.weights.residency,
                        group,
                        true,
                        primary,
                    ));
                }
            };
            crate::observability::add(
                &mut measurements.checkpoint_bytes,
                payload.byte_len(),
                &mut measurements.measurement_saturated,
            );
            tracing::debug!(
                execution_trace_id = execution.execution_trace_id().value(),
                token_position = execution.token_position().value(),
                token_id = execution.token_id().value(),
                operation_index,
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
        match self.weights.host_store.commit_group(
            group,
            &expected.tensor_ids,
            expected.byte_len,
            buffers,
        ) {
            Ok(()) => {}
            Err(source) => {
                let primary = RuntimeError::HostStore { group, source };
                return Err(fail_host_load(
                    &mut self.weights.host_store,
                    &mut self.weights.residency,
                    group,
                    true,
                    primary,
                ));
            }
        }
        match self.weights.host_store.validate_complete_group(
            group,
            &expected.tensor_ids,
            expected.byte_len,
        ) {
            Ok(()) => {}
            Err(source) => {
                let primary = RuntimeError::HostStore { group, source };
                return Err(fail_committed_host_load(
                    &mut self.weights.host_store,
                    &mut self.weights.residency,
                    group,
                    primary,
                ));
            }
        }
        match self
            .weights
            .residency
            .apply(group, ResidencyTransition::CompleteHostLoad)
        {
            Ok(()) => {
                tracing::info!(
                    execution_trace_id = execution.execution_trace_id().value(),
                    token_position = execution.token_position().value(),
                    token_id = execution.token_id().value(),
                    operation_index,
                    group_id = group.value(),
                    loaded_bytes = expected.byte_len,
                    resident_bytes = self.weights.host_store.resident_bytes(),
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
                    &mut self.weights.host_store,
                    &mut self.weights.residency,
                    group,
                    primary,
                ))
            }
        }
    }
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

pub(super) fn stored_byte_len(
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

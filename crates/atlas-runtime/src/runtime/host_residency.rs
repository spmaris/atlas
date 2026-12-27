use super::*;

impl<B: DeviceMemoryBackend> Runtime<B> {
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
                tracing::debug!(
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
        let mut prefetched = self.payloads.claim_read_ahead(&self.weights, group);
        for (position, tensor) in expected.tensors.iter().enumerate() {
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
                    let recycled = self.payloads.pool.take(tensor.byte_len);
                    let shared = match expected.tensors.get(position + 1) {
                        Some(next) if tensor.shares_range_with_next => Some(next),
                        Some(_) | None => None,
                    };
                    let range = atlas_checkpoint::PayloadRangeRequest {
                        offset: tensor.byte_offset,
                        length: tensor.byte_len,
                        shape: &tensor.shape,
                    };
                    let serial = match shared {
                        None => self.payloads.checkpoint.read_tensor_payload_range_into(
                            &tensor.logical_name,
                            tensor.tensor_byte_len,
                            range,
                            recycled,
                        ),
                        Some(next) => {
                            let buffers = [recycled, self.payloads.pool.take(next.byte_len)];
                            match self.payloads.checkpoint.read_shared_pair_into(
                                atlas_checkpoint::SharedPairRequest {
                                    codes: &tensor.logical_name,
                                    codes_byte_len: tensor.byte_len,
                                    scales: &next.logical_name,
                                    scales_byte_len: next.byte_len,
                                },
                                buffers,
                                &mut None,
                            ) {
                                Ok([codes, scales]) => {
                                    // The next pass takes this instead of reading.
                                    prefetched.pop_front();
                                    prefetched.push_front(Some(Ok(scales)));
                                    Ok(codes)
                                }
                                Err(error) => Err(error),
                            }
                        }
                    };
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

pub(super) fn build_expected_groups(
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
            let view = match member.resolve(tensor) {
                Ok(value) => value,
                Err(atlas_core::MemberError::ByteLengthOverflow) => {
                    return Err(RuntimeError::StoredByteLengthOverflow { tensor: tensor_id });
                }
                Err(source) => {
                    return Err(RuntimeError::InvalidGroupMember(
                        crate::InvalidGroupMember {
                            group: group_id,
                            tensor: tensor_id,
                            source,
                        },
                    ));
                }
            };
            let tensor_bytes = view.byte_len();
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
                byte_offset: view.byte_offset(),
                tensor_byte_len: view.tensor_byte_len(),
                role: member.role(),
                stored_dtype: tensor.stored_dtype(),
                shape: view.shape().to_vec(),
                shares_range_with_next: false,
            });
        }
        let previous = expected_groups.insert(
            group_id,
            ExpectedWeightGroup {
                kind: plan_group.kind().clone(),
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

/// Finds the members that one read of the checkpoint gives in pairs. Only whole
/// tensors that follow each other in their group are paired.
pub(super) fn mark_shared_ranges(
    groups: &mut BTreeMap<WeightGroupId, ExpectedWeightGroup>,
    checkpoint: &atlas_checkpoint::CheckpointIndex,
) {
    for group in groups.values_mut() {
        for first in 1..group.tensors.len() {
            if let [tensor, next] = &mut group.tensors[first - 1..=first] {
                tensor.shares_range_with_next = tensor.byte_len == tensor.tensor_byte_len
                    && next.byte_len == next.tensor_byte_len
                    && checkpoint.shares_stored_range(&tensor.logical_name, &next.logical_name);
            }
        }
    }
}

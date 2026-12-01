use super::*;

impl<B: DeviceMemoryBackend> Runtime<B> {
    pub(super) fn execute_operation(
        &mut self,
        operation_index: usize,
        input: OperationInput,
        measurements: &mut crate::observability::ExecutionMeasurements,
    ) -> Result<SchedulerActionOutcome, RuntimeError>
    where
        B: EmbeddingExecutionBackend,
    {
        let started = Instant::now();
        let execution = input.execution();
        let token = execution.token_id();
        let operation = match self.plan.operations().get(operation_index) {
            Some(value) => value,
            None => {
                return Err(RuntimeError::Scheduler(
                    crate::SchedulerError::UnknownOperation { operation_index },
                ));
            }
        };
        if operation.kind() != &OperationKind::Embedding {
            return Err(RuntimeError::UnsupportedOperation {
                operation: operation_index,
                kind: operation.kind().clone(),
            });
        }
        if !matches!(input, OperationInput::Token { .. }) {
            return Err(RuntimeError::Scheduler(
                crate::SchedulerError::InappropriateOperationInput {
                    operation: operation_index,
                    kind: operation.kind().clone(),
                    input,
                },
            ));
        }
        if operation.routed_weight_groups().is_some() {
            return Err(RuntimeError::EmbeddingRoutedGroups {
                operation: operation_index,
            });
        }
        let groups: Vec<WeightGroupId> = operation.required_weight_groups().collect();
        if groups.len() != 1 {
            return Err(RuntimeError::EmbeddingGroupCount {
                operation: operation_index,
                actual: groups.len(),
            });
        }
        let group = groups[0];
        let expected = match self.expected_groups.get(&group) {
            Some(value) => value,
            None => return Err(RuntimeError::UnknownWeightGroup { group }),
        };
        if expected.kind != WeightGroupKind::Embedding {
            return Err(RuntimeError::EmbeddingGroupKind {
                operation: operation_index,
                group,
                actual: expected.kind.clone(),
            });
        }
        if expected.tensors.len() != 1 {
            return Err(RuntimeError::EmbeddingTensorCount {
                group,
                actual: expected.tensors.len(),
            });
        }
        let tensor = &expected.tensors[0];
        if tensor.role != TensorRole::Weight {
            return Err(RuntimeError::EmbeddingTensorRole {
                tensor: tensor.id,
                actual: tensor.role,
            });
        }
        if tensor.shape.len() != 2 {
            return Err(RuntimeError::EmbeddingTensorRank {
                tensor: tensor.id,
                actual: tensor.shape.len(),
            });
        }
        let stored_element_bytes = match tensor.stored_dtype {
            StoredDType::F32 => 4_u64,
            StoredDType::Bf16 => 2_u64,
            actual => {
                return Err(RuntimeError::EmbeddingTensorDType {
                    tensor: tensor.id,
                    actual,
                });
            }
        };
        let expected_weight_bytes = match tensor.shape[0]
            .checked_mul(tensor.shape[1])
            .and_then(|elements| elements.checked_mul(stored_element_bytes))
        {
            Some(value) => value,
            None => return Err(RuntimeError::EmbeddingByteOverflow { tensor: tensor.id }),
        };
        if expected_weight_bytes != tensor.byte_len {
            return Err(RuntimeError::EmbeddingByteMismatch {
                tensor: tensor.id,
                expected: expected_weight_bytes,
                actual: tensor.byte_len,
            });
        }
        if token.value() >= tensor.shape[0] {
            return Err(RuntimeError::EmbeddingTokenOutOfBounds {
                token,
                vocabulary: tensor.shape[0],
            });
        }
        let state = match self.residency.state(group) {
            Some(value) => value,
            None => return Err(RuntimeError::UnknownWeightGroup { group }),
        };
        let stored_group = match (state.device(), self.device_store.group(group)) {
            (TierState::Resident, Some(value)) => value,
            (TierState::Resident, None) | (TierState::Absent, Some(_)) => {
                return Err(RuntimeError::DeviceStoreResidencyMismatch {
                    group,
                    device: state.device(),
                    store_present: self.device_store.group(group).is_some(),
                });
            }
            (device, _) => return Err(RuntimeError::DeviceStateNotReady { group, device }),
        };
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
        let stored_tensor = match stored_group.tensor(tensor.id) {
            Some(value) => value,
            None => {
                return Err(RuntimeError::DeviceStoreContentsMismatch {
                    group,
                    device: TierState::Resident,
                    source: DeviceStoreError::MembershipMismatch {
                        group,
                        expected: 1,
                        actual: 0,
                    },
                });
            }
        };
        if stored_tensor.role() != TensorRole::Weight {
            return Err(RuntimeError::EmbeddingTensorRole {
                tensor: tensor.id,
                actual: stored_tensor.role(),
            });
        }
        if stored_tensor.stored_dtype() != tensor.stored_dtype
            || stored_tensor.shape() != tensor.shape
            || stored_tensor.byte_len() != tensor.byte_len
            || stored_tensor.device_id() != self.device_memory.device().id()
        {
            return Err(RuntimeError::DeviceStoreContentsMismatch {
                group,
                device: TierState::Resident,
                source: DeviceStoreError::TensorByteMismatch {
                    group,
                    expected: tensor.byte_len,
                    actual: stored_tensor.byte_len(),
                },
            });
        }
        let hidden_size = tensor.shape[1];
        let streams = u64::from(self.plan.residual_streams().get());
        let row_bytes = match hidden_size.checked_mul(4) {
            Some(value) => value,
            None => return Err(RuntimeError::ActivationByteOverflow { tensor: tensor.id }),
        };
        let output_bytes = match row_bytes.checked_mul(streams) {
            Some(value) => value,
            None => return Err(RuntimeError::ActivationByteOverflow { tensor: tensor.id }),
        };
        let activation = match self.activation_store.reserve(output_bytes) {
            Ok(value) => value,
            Err(ActivationStoreError::CapacityExceeded { .. }) => {
                tracing::warn!(
                    execution_trace_id = execution.execution_trace_id().value(),
                    token_position = execution.token_position().value(),
                    operation_index,
                    token_id = token.value(),
                    group_id = group.value(),
                    tensor_id = tensor.id.value(),
                    backend_kind = self.device_memory.device().backend().name(),
                    device_ordinal = self.device_memory.device().ordinal(),
                    requested_bytes = output_bytes,
                    available_bytes = self.activation_store.available_bytes(),
                    phase = "reserve",
                    result = "refused",
                    "embedding activation capacity refused"
                );
                return Err(RuntimeError::InsufficientActivationCapacity {
                    required: output_bytes,
                    available: self.activation_store.available_bytes(),
                });
            }
            Err(source) => {
                return Err(RuntimeError::ActivationStore {
                    activation: ActivationId::new(0),
                    source,
                });
            }
        };
        let output = match self.device_memory.allocate_device_bytes(output_bytes) {
            Ok(value) => value,
            Err(source) => {
                tracing::error!(
                    execution_trace_id = execution.execution_trace_id().value(),
                    token_position = execution.token_position().value(),
                    operation_index,
                    token_id = token.value(),
                    activation_id = activation.value(),
                    group_id = group.value(),
                    tensor_id = tensor.id.value(),
                    backend_kind = self.device_memory.device().backend().name(),
                    device_ordinal = self.device_memory.device().ordinal(),
                    output_bytes,
                    phase = "allocate",
                    result = "failed",
                    error = %source,
                    "embedding activation allocation failed"
                );
                let primary = RuntimeError::ActivationAllocation { activation, source };
                return Err(cancel_activation_reservation(
                    &mut self.activation_store,
                    activation,
                    primary,
                ));
            }
        };
        let device_id = self.device_memory.device().id();
        let mut staged = StagedDeviceActivation::new(
            activation,
            StoredDType::F32,
            vec![streams, hidden_size],
            output_bytes,
            device_id,
            DeviceActivationSpan::new(0, 0, output_bytes),
        );
        let output_index = staged.push_allocation(output, output_bytes);
        let weight_span = *stored_tensor.span();
        let weight_allocation = match stored_group
            .allocations()
            .get(weight_span.allocation_index())
        {
            Some(value) => value.allocation(),
            None => {
                let primary = RuntimeError::DeviceStoreContentsMismatch {
                    group,
                    device: TierState::Resident,
                    source: DeviceStoreError::MissingAllocation {
                        group,
                        tensor: tensor.id,
                        allocation_index: weight_span.allocation_index(),
                    },
                };
                return Err(cleanup_staged_activation(
                    &mut self.activation_store,
                    &mut self.device_memory,
                    activation,
                    staged,
                    primary,
                    execution,
                    operation_index,
                ));
            }
        };
        tracing::info!(
            execution_trace_id = execution.execution_trace_id().value(),
            token_position = execution.token_position().value(),
            operation_index,
            token_id = token.value(),
            group_id = group.value(),
            tensor_id = tensor.id.value(),
            backend_kind = self.device_memory.device().backend().name(),
            device_ordinal = self.device_memory.device().ordinal(),
            weight_dtype = ?tensor.stored_dtype,
            output_dtype = ?StoredDType::F32,
            vocabulary = tensor.shape[0],
            hidden_size,
            streams,
            output_bytes,
            phase = "execute",
            "executing embedding lookup"
        );
        // One existing single-row embedding execution per residual stream, each
        // into its own sub-span of the single output allocation. A plan with
        // one stream performs exactly one execution into the whole allocation.
        for stream_row in 0..streams {
            let weight_view = match DeviceAllocationView::new(
                weight_allocation,
                weight_span.offset(),
                weight_span.length(),
            ) {
                Ok(value) => value,
                Err(source) => {
                    let primary = RuntimeError::EmbeddingExecution {
                        operation: operation_index,
                        token,
                        activation,
                        source,
                    };
                    return Err(cleanup_staged_activation(
                        &mut self.activation_store,
                        &mut self.device_memory,
                        activation,
                        staged,
                        primary,
                        execution,
                        operation_index,
                    ));
                }
            };
            let output_allocation = match staged.allocation_mut(output_index) {
                Some(value) => value,
                None => {
                    let primary = RuntimeError::ActivationStore {
                        activation,
                        source: ActivationStoreError::MissingAllocation {
                            index: output_index,
                        },
                    };
                    return Err(cleanup_staged_activation(
                        &mut self.activation_store,
                        &mut self.device_memory,
                        activation,
                        staged,
                        primary,
                        execution,
                        operation_index,
                    ));
                }
            };
            // Saturation cannot be reached (`output_bytes` was checked above);
            // if it ever were, the span check below fails with a typed error.
            let row_offset = stream_row.saturating_mul(row_bytes);
            let output_view =
                match DeviceAllocationViewMut::new(output_allocation, row_offset, row_bytes) {
                    Ok(value) => value,
                    Err(source) => {
                        let primary = RuntimeError::EmbeddingExecution {
                            operation: operation_index,
                            token,
                            activation,
                            source,
                        };
                        return Err(cleanup_staged_activation(
                            &mut self.activation_store,
                            &mut self.device_memory,
                            activation,
                            staged,
                            primary,
                            execution,
                            operation_index,
                        ));
                    }
                };
            let execution_started = Instant::now();
            let result = self.device_memory.execute_embedding_to_f32(
                weight_view,
                &tensor.shape,
                tensor.stored_dtype,
                token,
                output_view,
            );
            crate::observability::add_time(
                &mut measurements.execution_nanoseconds,
                execution_started.elapsed().as_nanos(),
                &mut measurements.measurement_saturated,
            );
            match result {
                Ok(()) => {}
                Err(source) => {
                    tracing::error!(
                        execution_trace_id = execution.execution_trace_id().value(),
                        token_position = execution.token_position().value(),
                        operation_index,
                        token_id = token.value(),
                        activation_id = activation.value(),
                        group_id = group.value(),
                        tensor_id = tensor.id.value(),
                        backend_kind = self.device_memory.device().backend().name(),
                        device_ordinal = self.device_memory.device().ordinal(),
                        weight_dtype = ?tensor.stored_dtype,
                        output_dtype = ?StoredDType::F32,
                        vocabulary = tensor.shape[0],
                        hidden_size,
                        streams,
                        stream_row,
                        output_bytes,
                        phase = "execute",
                        result = "failed",
                        error = %source,
                        "embedding execution failed"
                    );
                    let primary = RuntimeError::EmbeddingExecution {
                        operation: operation_index,
                        token,
                        activation,
                        source,
                    };
                    return Err(cleanup_staged_activation(
                        &mut self.activation_store,
                        &mut self.device_memory,
                        activation,
                        staged,
                        primary,
                        execution,
                        operation_index,
                    ));
                }
            }
        }
        let synchronization_started = Instant::now();
        let result = self.device_memory.synchronize_embedding_execution();
        crate::observability::add_time(
            &mut measurements.synchronization_nanoseconds,
            synchronization_started.elapsed().as_nanos(),
            &mut measurements.measurement_saturated,
        );
        match result {
            Ok(()) => {}
            Err(source) => {
                tracing::error!(
                    execution_trace_id = execution.execution_trace_id().value(),
                    token_position = execution.token_position().value(),
                    operation_index,
                    token_id = token.value(),
                    activation_id = activation.value(),
                    group_id = group.value(),
                    tensor_id = tensor.id.value(),
                    backend_kind = self.device_memory.device().backend().name(),
                    device_ordinal = self.device_memory.device().ordinal(),
                    weight_dtype = ?tensor.stored_dtype,
                    output_dtype = ?StoredDType::F32,
                    vocabulary = tensor.shape[0],
                    hidden_size,
                    output_bytes,
                    phase = "synchronize",
                    result = "failed",
                    error = %source,
                    "embedding execution synchronization failed"
                );
                let primary = RuntimeError::EmbeddingSynchronize {
                    operation: operation_index,
                    activation,
                    source,
                };
                return Err(cleanup_staged_activation(
                    &mut self.activation_store,
                    &mut self.device_memory,
                    activation,
                    staged,
                    primary,
                    execution,
                    operation_index,
                ));
            }
        }
        match self.activation_store.commit(activation, staged) {
            Ok(()) => {}
            Err(failure) => {
                let (source, recovered) = failure.into_parts();
                tracing::error!(
                    execution_trace_id = execution.execution_trace_id().value(),
                    token_position = execution.token_position().value(),
                    operation_index,
                    token_id = token.value(),
                    activation_id = activation.value(),
                    group_id = group.value(),
                    tensor_id = tensor.id.value(),
                    backend_kind = self.device_memory.device().backend().name(),
                    device_ordinal = self.device_memory.device().ordinal(),
                    output_dtype = ?StoredDType::F32,
                    hidden_size,
                    output_bytes,
                    phase = "commit",
                    result = "failed",
                    error = %source,
                    "embedding activation publication failed"
                );
                let primary = RuntimeError::ActivationStore { activation, source };
                return Err(cleanup_staged_activation(
                    &mut self.activation_store,
                    &mut self.device_memory,
                    activation,
                    recovered,
                    primary,
                    execution,
                    operation_index,
                ));
            }
        }
        tracing::info!(
                    execution_trace_id = execution.execution_trace_id().value(),
                    token_position = execution.token_position().value(),
            operation_index,
            token_id = token.value(),
            activation_id = activation.value(),
            group_id = group.value(),
            tensor_id = tensor.id.value(),
            backend_kind = self.device_memory.device().backend().name(),
            device_ordinal = self.device_memory.device().ordinal(),
            output_dtype = ?StoredDType::F32,
            hidden_size,
            output_bytes,
            phase = "commit",
            result = "completed",
            elapsed_microseconds = elapsed_microseconds(started),
            "published embedding activation"
        );
        Ok(SchedulerActionOutcome::Executed {
            operation_index,
            activation,
            logical_dtype: StoredDType::F32,
            shape: [streams, hidden_size],
            byte_len: output_bytes,
        })
    }
}

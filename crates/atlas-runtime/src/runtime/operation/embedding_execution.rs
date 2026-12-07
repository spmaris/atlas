use super::embedding_validation::{EmbeddingContext, EmbeddingWeights};
use super::*;
use crate::runtime::wait_unless_deferred;

pub(super) fn execute_embedding_rows<B: DeviceMemoryBackend + EmbeddingExecutionBackend>(
    device: &mut EmbeddingDevice<'_, B>,
    context: &EmbeddingContext<'_, B::Allocation>,
    activation: ActivationId,
    mut staged: StagedDeviceActivation<B::Allocation>,
    output_index: usize,
    measurements: &mut crate::observability::ExecutionMeasurements,
) -> Result<StagedDeviceActivation<B::Allocation>, RuntimeError> {
    let activation_store = &mut *device.activation_store;
    let device_memory = &mut *device.device_memory;
    let EmbeddingContext {
        execution,
        operation_index,
        token,
        group,
        tensor,
        weights,
        hidden_size,
        streams,
        row_bytes,
        output_bytes,
    } = *context;
    // The resident table is read at the token's row. A checkpoint row buffer
    // holds that one row: the same kernel reads it as row 0 of a one-row table.
    let row_shape = [1_u64, hidden_size];
    let (weight_allocation, weight_offset, weight_length, weight_shape, kernel_token) =
        match weights {
            EmbeddingWeights::Table {
                group: stored_group,
                tensor: stored_tensor,
            } => {
                let weight_span = *stored_tensor.span();
                match stored_group
                    .allocations()
                    .get(weight_span.allocation_index())
                {
                    Some(value) => (
                        value.allocation(),
                        weight_span.offset(),
                        weight_span.length(),
                        tensor.shape.as_slice(),
                        token,
                    ),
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
                            activation_store,
                            device_memory,
                            activation,
                            staged,
                            primary,
                            execution,
                            operation_index,
                        ));
                    }
                }
            }
            EmbeddingWeights::Row { allocation, bytes } => (
                allocation,
                0,
                bytes,
                row_shape.as_slice(),
                atlas_core::TokenId::new(0),
            ),
        };
    tracing::info!(
        execution_trace_id = execution.execution_trace_id().value(),
        token_position = execution.token_position().value(),
        operation_index,
        token_id = token.value(),
        group_id = group.value(),
        tensor_id = tensor.id.value(),
        backend_kind = device_memory.device().backend().name(),
        device_ordinal = device_memory.device().ordinal(),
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
        let weight_view =
            match DeviceAllocationView::new(weight_allocation, weight_offset, weight_length) {
                Ok(value) => value,
                Err(source) => {
                    let primary = RuntimeError::EmbeddingExecution {
                        operation: operation_index,
                        token,
                        activation,
                        source,
                    };
                    return Err(cleanup_staged_activation(
                        activation_store,
                        device_memory,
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
                    activation_store,
                    device_memory,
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
                        activation_store,
                        device_memory,
                        activation,
                        staged,
                        primary,
                        execution,
                        operation_index,
                    ));
                }
            };
        let execution_started = Instant::now();
        let result = device_memory.execute_embedding_to_f32(
            weight_view,
            weight_shape,
            tensor.stored_dtype,
            kernel_token,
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
                    backend_kind = device_memory.device().backend().name(),
                    device_ordinal = device_memory.device().ordinal(),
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
                    activation_store,
                    device_memory,
                    activation,
                    staged,
                    primary,
                    execution,
                    operation_index,
                ));
            }
        }
    }
    Ok(staged)
}

pub(super) fn synchronize_embedding<B: DeviceMemoryBackend + EmbeddingExecutionBackend>(
    device: &mut EmbeddingDevice<'_, B>,
    context: &EmbeddingContext<'_, B::Allocation>,
    activation: ActivationId,
    staged: StagedDeviceActivation<B::Allocation>,
    measurements: &mut crate::observability::ExecutionMeasurements,
) -> Result<StagedDeviceActivation<B::Allocation>, RuntimeError> {
    let activation_store = &mut *device.activation_store;
    let device_memory = &mut *device.device_memory;
    let EmbeddingContext {
        execution,
        operation_index,
        token,
        group,
        tensor,
        hidden_size,
        output_bytes,
        ..
    } = *context;
    let synchronization_started = Instant::now();
    let result = wait_unless_deferred(measurements.defer, || device_memory.wait());
    crate::observability::add_time(
        &mut measurements.synchronization_nanoseconds,
        synchronization_started.elapsed().as_nanos(),
        &mut measurements.measurement_saturated,
    );
    match result {
        Ok(()) => Ok(staged),
        Err(source) => {
            tracing::error!(
                execution_trace_id = execution.execution_trace_id().value(),
                token_position = execution.token_position().value(),
                operation_index,
                token_id = token.value(),
                activation_id = activation.value(),
                group_id = group.value(),
                tensor_id = tensor.id.value(),
                backend_kind = device_memory.device().backend().name(),
                device_ordinal = device_memory.device().ordinal(),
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
            Err(cleanup_staged_activation(
                activation_store,
                device_memory,
                activation,
                staged,
                primary,
                execution,
                operation_index,
            ))
        }
    }
}

pub(super) fn commit_embedding_activation<B: DeviceMemoryBackend + EmbeddingExecutionBackend>(
    device: &mut EmbeddingDevice<'_, B>,
    context: &EmbeddingContext<'_, B::Allocation>,
    activation: ActivationId,
    staged: StagedDeviceActivation<B::Allocation>,
) -> Result<(), RuntimeError> {
    let activation_store = &mut *device.activation_store;
    let device_memory = &mut *device.device_memory;
    let EmbeddingContext {
        execution,
        operation_index,
        token,
        group,
        tensor,
        hidden_size,
        output_bytes,
        ..
    } = *context;
    match activation_store.commit(activation, staged) {
        Ok(()) => Ok(()),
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
                backend_kind = device_memory.device().backend().name(),
                device_ordinal = device_memory.device().ordinal(),
                output_dtype = ?StoredDType::F32,
                hidden_size,
                output_bytes,
                phase = "commit",
                result = "failed",
                error = %source,
                "embedding activation publication failed"
            );
            let primary = RuntimeError::ActivationStore { activation, source };
            Err(cleanup_staged_activation(
                activation_store,
                device_memory,
                activation,
                recovered,
                primary,
                execution,
                operation_index,
            ))
        }
    }
}

pub(super) fn publish_embedding_outcome<B: DeviceMemoryBackend, A>(
    device: &EmbeddingDevice<'_, B>,
    context: &EmbeddingContext<'_, A>,
    activation: ActivationId,
    started: Instant,
) -> SchedulerActionOutcome {
    let EmbeddingContext {
        execution,
        operation_index,
        token,
        group,
        tensor,
        hidden_size,
        streams,
        output_bytes,
        ..
    } = *context;
    tracing::info!(
        execution_trace_id = execution.execution_trace_id().value(),
        token_position = execution.token_position().value(),
        operation_index,
        token_id = token.value(),
        activation_id = activation.value(),
        group_id = group.value(),
        tensor_id = tensor.id.value(),
        backend_kind = device.device_memory.device().backend().name(),
        device_ordinal = device.device_memory.device().ordinal(),
        output_dtype = ?StoredDType::F32,
        hidden_size,
        output_bytes,
        phase = "commit",
        result = "completed",
        elapsed_microseconds = elapsed_microseconds(started),
        "published embedding activation"
    );
    SchedulerActionOutcome::Executed {
        operation_index,
        activation,
        logical_dtype: StoredDType::F32,
        shape: [streams, hidden_size],
        byte_len: output_bytes,
    }
}

use super::embedding_validation::EmbeddingContext;
use super::*;

pub(super) fn reserve_embedding_activation<B: DeviceMemoryBackend, A>(
    device: &mut EmbeddingDevice<'_, B>,
    context: &EmbeddingContext<'_, A>,
) -> Result<ActivationId, RuntimeError> {
    let activation_store = &mut *device.activation_store;
    let device_memory = &mut *device.device_memory;
    let EmbeddingContext {
        execution,
        operation_index,
        token,
        group,
        tensor,
        output_bytes,
        ..
    } = *context;
    match activation_store.reserve(output_bytes) {
        Ok(value) => Ok(value),
        Err(ActivationStoreError::CapacityExceeded { .. }) => {
            tracing::warn!(
                execution_trace_id = execution.execution_trace_id().value(),
                token_position = execution.token_position().value(),
                operation_index,
                token_id = token.value(),
                group_id = group.value(),
                tensor_id = tensor.id.value(),
                backend_kind = device_memory.device().backend().name(),
                device_ordinal = device_memory.device().ordinal(),
                requested_bytes = output_bytes,
                available_bytes = activation_store.available_bytes(),
                phase = "reserve",
                result = "refused",
                "embedding activation capacity refused"
            );
            Err(RuntimeError::InsufficientActivationCapacity {
                required: output_bytes,
                available: activation_store.available_bytes(),
            })
        }
        Err(source) => Err(RuntimeError::ActivationStore {
            activation: ActivationId::new(0),
            source,
        }),
    }
}

pub(super) fn stage_embedding_output<B: DeviceMemoryBackend, A>(
    device: &mut EmbeddingDevice<'_, B>,
    context: &EmbeddingContext<'_, A>,
    activation: ActivationId,
) -> Result<(StagedDeviceActivation<B::Allocation>, usize), RuntimeError> {
    let activation_store = &mut *device.activation_store;
    let device_memory = &mut *device.device_memory;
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
    let output = match device_memory.allocate_device_bytes(output_bytes) {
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
                backend_kind = device_memory.device().backend().name(),
                device_ordinal = device_memory.device().ordinal(),
                output_bytes,
                phase = "allocate",
                result = "failed",
                error = %source,
                "embedding activation allocation failed"
            );
            let primary = RuntimeError::ActivationAllocation { activation, source };
            return Err(cancel_activation_reservation(
                activation_store,
                activation,
                primary,
            ));
        }
    };
    let device_id = device_memory.device().id();
    let mut staged = StagedDeviceActivation::new(
        activation,
        StoredDType::F32,
        vec![streams, hidden_size],
        output_bytes,
        device_id,
        DeviceActivationSpan::new(0, 0, output_bytes),
    );
    let output_index = staged.push_allocation(output, output_bytes);
    Ok((staged, output_index))
}

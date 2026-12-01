use super::*;

/// Strict single-row view: only a committed F32 `[1, width]` activation is
/// accepted. Any other row count is refused through the caller's own typed
/// contract error, so every single-row consumer rejects multi-row (residual
/// stream) activations explicitly. Multi-row consumers use
/// `DeviceActivationStore::rows_view`.
pub(crate) fn activation_view_1d<A: DeviceAllocation>(
    store: &DeviceActivationStore<A>,
    id: ActivationId,
    expected_width: Option<u64>,
    device: DeviceId,
    contract_error: impl Fn() -> RuntimeError,
    backend_error: impl FnOnce(BackendError) -> RuntimeError,
) -> Result<(DeviceAllocationView<'_, A>, u64, u64), RuntimeError> {
    let activation = match store.activation(id) {
        Some(value) => value,
        None => return Err(contract_error()),
    };
    if activation.logical_dtype() != StoredDType::F32
        || activation.device_id() != device
        || activation.shape().len() != 2
        || activation.shape()[0] != 1
    {
        return Err(contract_error());
    }
    let width = activation.shape()[1];
    if width == 0 {
        return Err(contract_error());
    }
    if let Some(expected) = expected_width
        && width != expected
    {
        return Err(contract_error());
    }
    let bytes = match width.checked_mul(4) {
        Some(value) => value,
        None => return Err(contract_error()),
    };
    if activation.byte_len() != bytes || activation.span().length() != bytes {
        return Err(contract_error());
    }
    let span = activation.span();
    let owned = match activation.allocations().get(span.allocation_index()) {
        Some(value) => value,
        None => return Err(contract_error()),
    };
    if owned.byte_len() != owned.allocation().byte_len() {
        return Err(contract_error());
    }
    let view = match DeviceAllocationView::new(owned.allocation(), span.offset(), span.length()) {
        Ok(value) => value,
        Err(source) => return Err(backend_error(source)),
    };
    if view.device_id() != device || !view.offset().is_multiple_of(4) {
        return Err(contract_error());
    }
    Ok((view, width, bytes))
}

pub(super) fn weight_view_1d<A: DeviceAllocation>(
    store: &DeviceStore<A>,
    group: WeightGroupId,
    tensor: TensorId,
    operation: usize,
) -> Result<DeviceAllocationView<'_, A>, RuntimeError> {
    let stored_group = match store.group(group) {
        Some(value) => value,
        None => return Err(RuntimeError::NormalizationContract { operation }),
    };
    let stored_tensor = match stored_group.tensor(tensor) {
        Some(value) => value,
        None => return Err(RuntimeError::NormalizationContract { operation }),
    };
    let span = stored_tensor.span();
    let allocation = match stored_group.allocations().get(span.allocation_index()) {
        Some(value) => value,
        None => return Err(RuntimeError::NormalizationContract { operation }),
    };
    if allocation.byte_len() != allocation.allocation().byte_len() {
        return Err(RuntimeError::NormalizationContract { operation });
    }
    match DeviceAllocationView::new(allocation.allocation(), span.offset(), span.length()) {
        Ok(value) => Ok(value),
        Err(source) => Err(RuntimeError::NormalizationBackend {
            operation,
            phase: NumericalExecutionOperation::Execute,
            source,
        }),
    }
}

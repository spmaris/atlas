use crate::{BackendError, DeviceAllocationView, DeviceAllocationViewMut, DeviceMemoryBackend};
pub trait SingleTokenAttentionExecutionBackend: DeviceMemoryBackend {
    fn execute_single_token_attention(
        &mut self,
        query: DeviceAllocationView<'_, Self::Allocation>,
        key: DeviceAllocationView<'_, Self::Allocation>,
        value: DeviceAllocationView<'_, Self::Allocation>,
        heads: u64,
        head_dimension: u64,
        output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError>;
    fn synchronize_attention(&mut self) -> Result<(), BackendError>;
}
pub(crate) fn validate<A: crate::DeviceAllocation>(
    device: crate::DeviceId,
    q: &DeviceAllocationView<'_, A>,
    k: &DeviceAllocationView<'_, A>,
    v: &DeviceAllocationView<'_, A>,
    heads: u64,
    width: u64,
    output: &DeviceAllocationViewMut<'_, A>,
) -> Result<u64, BackendError> {
    use crate::numerical::*;
    let features = match head_features(heads, width, NumericalPrimitive::SingleTokenAttention) {
        Ok(v) => v,
        Err(e) => return Err(e),
    };
    let bytes = features * 4;
    for (view, operand) in [
        (q, NumericalOperand::Query),
        (k, NumericalOperand::Key),
        (v, NumericalOperand::Value),
    ] {
        match check_read(device, view, bytes, 4, operand) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
    }
    match check_write(device, output, bytes) {
        Ok(()) => Ok(bytes),
        Err(e) => Err(e),
    }
}

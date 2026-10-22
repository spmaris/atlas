use crate::{BackendError, DeviceAllocationView, DeviceAllocationViewMut, DeviceMemoryBackend};
pub trait ResidualExecutionBackend: DeviceMemoryBackend {
    fn execute_residual_add(
        &mut self,
        left: DeviceAllocationView<'_, Self::Allocation>,
        right: DeviceAllocationView<'_, Self::Allocation>,
        features: u64,
        output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError>;
    fn synchronize_residual(&mut self) -> Result<(), BackendError>;
}
pub(crate) fn validate<A: crate::DeviceAllocation>(
    device: crate::DeviceId,
    left: &DeviceAllocationView<'_, A>,
    right: &DeviceAllocationView<'_, A>,
    features: u64,
    output: &DeviceAllocationViewMut<'_, A>,
) -> Result<u64, BackendError> {
    use crate::numerical::*;
    let bytes = match f32_bytes(features, NumericalPrimitive::Residual) {
        Ok(v) => v,
        Err(e) => return Err(e),
    };
    for (view, operand) in [
        (left, NumericalOperand::Left),
        (right, NumericalOperand::Right),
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

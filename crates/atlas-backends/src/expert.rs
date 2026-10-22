use crate::numerical::{check_read, check_write, f32_bytes};
use crate::{
    BackendError, DeviceAllocation, DeviceAllocationView, DeviceAllocationViewMut, DeviceId,
    DeviceMemoryBackend, NumericalOperand, NumericalPrimitive,
};
/// Upper-clamped gate then SiLU. A zero limit disables clamping.
pub trait SiluExecutionBackend: DeviceMemoryBackend {
    fn execute_silu(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        features: u64,
        limit: f32,
        output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError>;
    fn synchronize_silu(&mut self) -> Result<(), BackendError>;
}
pub trait MultiplyExecutionBackend: DeviceMemoryBackend {
    fn execute_multiply(
        &mut self,
        left: DeviceAllocationView<'_, Self::Allocation>,
        right: DeviceAllocationView<'_, Self::Allocation>,
        features: u64,
        limit: f32,
        output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError>;
    fn synchronize_multiply(&mut self) -> Result<(), BackendError>;
}
pub trait ScaleExecutionBackend: DeviceMemoryBackend {
    fn execute_scale(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        features: u64,
        scale: f32,
        output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError>;
    fn synchronize_scale(&mut self) -> Result<(), BackendError>;
}
pub(crate) fn validate<A: DeviceAllocation>(
    device: DeviceId,
    input: &DeviceAllocationView<'_, A>,
    features: u64,
    scalar: f32,
    p: NumericalPrimitive,
    output: &DeviceAllocationViewMut<'_, A>,
) -> Result<u64, BackendError> {
    if !scalar.is_finite() || (p != NumericalPrimitive::Scale && scalar < 0.) {
        return Err(BackendError::ExpertScalar);
    }
    let bytes = match f32_bytes(features, p) {
        Ok(v) => v,
        Err(e) => return Err(e),
    };
    match check_read(device, input, bytes, 4, NumericalOperand::Input) {
        Ok(()) => {}
        Err(e) => return Err(e),
    };
    match check_write(device, output, bytes) {
        Ok(()) => Ok(bytes),
        Err(e) => Err(e),
    }
}

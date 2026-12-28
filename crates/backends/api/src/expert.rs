use crate::numerical::{check_read, check_write, f32_bytes};
use crate::{
    BackendError, DeviceAllocation, DeviceAllocationView, DeviceAllocationViewMut, DeviceId,
    DeviceMemoryBackend, NumericalOperand, NumericalPrimitive,
    execute_gated_product_rows_individually,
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
}
pub trait ScaleExecutionBackend: DeviceMemoryBackend {
    fn execute_scale(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        features: u64,
        scale: f32,
        output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError>;
}
/// Upper-clamped gate, SiLU, then the product with the symmetrically clamped `up`
/// operand and, when `scale` is present, the product with that scale: the three
/// elementwise stages as one launch, each step one rounded `f32` operation. A zero
/// `limit` disables both clamps; an absent scale performs no multiplication.
pub trait GatedProductExecutionBackend: DeviceMemoryBackend {
    fn execute_gated_product(
        &mut self,
        gate: DeviceAllocationView<'_, Self::Allocation>,
        up: DeviceAllocationView<'_, Self::Allocation>,
        features: u64,
        limit: f32,
        scale: Option<f32>,
        output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError>;
    /// The same for `scales.len()` consecutive rows of `features` values, row `k`
    /// with `scales[k]`. Bits equal those of one call per row.
    fn execute_gated_product_rows(
        &mut self,
        gate: DeviceAllocationView<'_, Self::Allocation>,
        up: DeviceAllocationView<'_, Self::Allocation>,
        features: u64,
        limit: f32,
        scales: &[f32],
        output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        execute_gated_product_rows_individually(self, &gate, &up, features, limit, scales, output)
    }
}
pub fn validate_gated_product<A: DeviceAllocation>(
    device: DeviceId,
    gate: &DeviceAllocationView<'_, A>,
    up: &DeviceAllocationView<'_, A>,
    features: u64,
    limit: f32,
    scale: Option<f32>,
    output: &DeviceAllocationViewMut<'_, A>,
) -> Result<u64, BackendError> {
    if scale.is_some_and(|v| !v.is_finite()) {
        return Err(BackendError::ExpertScalar);
    }
    let bytes = match validate(
        device,
        gate,
        features,
        limit,
        NumericalPrimitive::GatedProduct,
        output,
    ) {
        Ok(v) => v,
        Err(e) => return Err(e),
    };
    match check_read(device, up, bytes, 4, NumericalOperand::Right) {
        Ok(()) => Ok(bytes),
        Err(e) => Err(e),
    }
}
pub fn validate<A: DeviceAllocation>(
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

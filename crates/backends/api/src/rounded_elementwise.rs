use crate::numerical::{check_mut, check_read, check_write, f32_bytes};
use crate::{
    BackendError, DeviceAllocation, DeviceAllocationView, DeviceAllocationViewMut, DeviceId,
    DeviceMemoryBackend, NumericalOperand, NumericalPrimitive,
};
use atlas_core::ActivationPrecision;

/// Elementwise operations of the Qwen4 expert block and residual adds. Every
/// result is rounded to the activation precision after each PyTorch bf16
/// tensor boundary, and multiply and add are never fused.
pub trait RoundedElementwiseExecutionBackend: DeviceMemoryBackend {
    /// `out = r(r(silu(gate)) * up)`.
    fn execute_rounded_glu(
        &mut self,
        gate: DeviceAllocationView<'_, Self::Allocation>,
        up: DeviceAllocationView<'_, Self::Allocation>,
        features: u64,
        precision: ActivationPrecision,
        output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError>;

    /// `out = r(left + right)`.
    fn execute_rounded_add(
        &mut self,
        left: DeviceAllocationView<'_, Self::Allocation>,
        right: DeviceAllocationView<'_, Self::Allocation>,
        features: u64,
        precision: ActivationPrecision,
        output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError>;

    /// `accumulator = r(accumulator + r(contribution * weight))`: one routed
    /// expert joins the running sum. The caller visits experts in ascending id
    /// order and starts from a zeroed accumulator.
    fn execute_rounded_weighted_accumulate(
        &mut self,
        contribution: DeviceAllocationView<'_, Self::Allocation>,
        weight: f32,
        features: u64,
        precision: ActivationPrecision,
        accumulator: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError>;

    /// `out = r(base + r(r(sigmoid(gate_logit)) * gated))` with a one-element
    /// gate logit: the shared expert joins the routed sum.
    fn execute_rounded_gated_add(
        &mut self,
        base: DeviceAllocationView<'_, Self::Allocation>,
        gated: DeviceAllocationView<'_, Self::Allocation>,
        gate_logit: DeviceAllocationView<'_, Self::Allocation>,
        features: u64,
        precision: ActivationPrecision,
        output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError>;
}

const PRIMITIVE: NumericalPrimitive = NumericalPrimitive::RoundedElementwise;

/// Two read operands and one output of `features` F32 values.
pub fn validate_binary<A: DeviceAllocation>(
    device: DeviceId,
    left: &DeviceAllocationView<'_, A>,
    right: &DeviceAllocationView<'_, A>,
    features: u64,
    output: &DeviceAllocationViewMut<'_, A>,
) -> Result<u64, BackendError> {
    let bytes = match f32_bytes(features, PRIMITIVE) {
        Ok(v) => v,
        Err(e) => return Err(e),
    };
    match check_read(device, left, bytes, 4, NumericalOperand::Left) {
        Ok(()) => {}
        Err(e) => return Err(e),
    }
    match check_read(device, right, bytes, 4, NumericalOperand::Right) {
        Ok(()) => {}
        Err(e) => return Err(e),
    }
    match check_write(device, output, bytes) {
        Ok(()) => Ok(bytes),
        Err(e) => Err(e),
    }
}

pub fn validate_weighted_accumulate<A: DeviceAllocation>(
    device: DeviceId,
    contribution: &DeviceAllocationView<'_, A>,
    weight: f32,
    features: u64,
    accumulator: &DeviceAllocationViewMut<'_, A>,
) -> Result<u64, BackendError> {
    if !weight.is_finite() {
        return Err(BackendError::ExpertScalar);
    }
    let bytes = match f32_bytes(features, PRIMITIVE) {
        Ok(v) => v,
        Err(e) => return Err(e),
    };
    match check_read(device, contribution, bytes, 4, NumericalOperand::Input) {
        Ok(()) => {}
        Err(e) => return Err(e),
    }
    match check_mut(device, accumulator, bytes, NumericalOperand::State) {
        Ok(()) => Ok(bytes),
        Err(e) => Err(e),
    }
}

pub fn validate_gated_add<A: DeviceAllocation>(
    device: DeviceId,
    base: &DeviceAllocationView<'_, A>,
    gated: &DeviceAllocationView<'_, A>,
    gate_logit: &DeviceAllocationView<'_, A>,
    features: u64,
    output: &DeviceAllocationViewMut<'_, A>,
) -> Result<u64, BackendError> {
    let bytes = match validate_binary(device, base, gated, features, output) {
        Ok(v) => v,
        Err(e) => return Err(e),
    };
    match check_read(device, gate_logit, 4, 4, NumericalOperand::Gate) {
        Ok(()) => Ok(bytes),
        Err(e) => Err(e),
    }
}

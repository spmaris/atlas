use crate::{BackendError, DeviceAllocationView, DeviceAllocationViewMut, DeviceMemoryBackend};
use atlas_core::StoredDType;
pub trait RmsNormalizationExecutionBackend: DeviceMemoryBackend {
    fn execute_rms_normalization(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        weights: DeviceAllocationView<'_, Self::Allocation>,
        features: u64,
        dtype: StoredDType,
        epsilon: f32,
        output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError>;
    fn synchronize_rms_normalization(&mut self) -> Result<(), BackendError>;
}
pub(crate) fn validate<A: crate::DeviceAllocation>(
    device: crate::DeviceId,
    input: &DeviceAllocationView<'_, A>,
    weights: &DeviceAllocationView<'_, A>,
    features: u64,
    dtype: StoredDType,
    epsilon: f32,
    output: &DeviceAllocationViewMut<'_, A>,
) -> Result<u64, BackendError> {
    use crate::{NumericalPrimitive::RmsNormalization, numerical::*};
    let bytes = match f32_bytes(features, RmsNormalization) {
        Ok(v) => v,
        Err(e) => return Err(e),
    };
    if !epsilon.is_finite() || epsilon <= 0. {
        return Err(invalid(RmsNormalization, NumericalGeometryFailure::Epsilon));
    }
    let width = match dtype {
        StoredDType::F32 => 4,
        StoredDType::Bf16 => 2,
        _ => return Err(BackendError::NormalizationDType { dtype }),
    };
    match check_read(device, input, bytes, 4, NumericalOperand::Input) {
        Ok(()) => {}
        Err(e) => return Err(e),
    }
    match check_read(
        device,
        weights,
        features * width,
        width,
        NumericalOperand::Weights,
    ) {
        Ok(()) => {}
        Err(e) => return Err(e),
    }
    match check_write(device, output, bytes) {
        Ok(()) => Ok(bytes),
        Err(e) => Err(e),
    }
}

use crate::{
    BackendError, DeviceAllocation, DeviceAllocationView, DeviceAllocationViewMut, DeviceId,
    DeviceMemoryBackend, LinearGeometry,
};
use atlas_core::{ActivationPrecision, StoredDType};

/// Bias-free single-token matrix-vector product that accumulates every output
/// as one plain left-to-right F32 chain over the columns (unlike
/// `LinearExecutionBackend`, which sums in column blocks) and rounds each
/// output to the activation precision. Row-range projections are expressed by
/// the offset and length of the weight view. I8 weights are row-major codes
/// with one F32 scale per row in `row_scales` (a view aligned to `weights`,
/// present exactly for I8): each output is the scale times the 64-lane parallel
/// sum of code-times-input products, rounded, whatever the summation order.
pub trait SequentialLinearExecutionBackend: DeviceMemoryBackend {
    #[allow(
        clippy::too_many_arguments,
        reason = "the operation is the explicit geometry plus its operand views"
    )]
    fn execute_sequential_linear(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        weights: DeviceAllocationView<'_, Self::Allocation>,
        row_scales: Option<DeviceAllocationView<'_, Self::Allocation>>,
        input_features: u64,
        output_features: u64,
        stored_weight_dtype: StoredDType,
        precision: ActivationPrecision,
        output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError>;
}

#[allow(
    clippy::too_many_arguments,
    reason = "the operation is the explicit geometry plus its operand views"
)]
pub fn validate_sequential_linear<A: DeviceAllocation>(
    device: DeviceId,
    input: &DeviceAllocationView<'_, A>,
    weights: &DeviceAllocationView<'_, A>,
    row_scales: Option<&DeviceAllocationView<'_, A>>,
    input_features: u64,
    output_features: u64,
    dtype: StoredDType,
    output: &DeviceAllocationViewMut<'_, A>,
) -> Result<LinearGeometry, BackendError> {
    let geometry = match LinearGeometry::new_sequential(input_features, output_features, dtype) {
        Ok(v) => v,
        Err(e) => return Err(e),
    };
    match geometry.validate_row_scales(device, row_scales, dtype) {
        Ok(()) => {}
        Err(e) => return Err(e),
    }
    match geometry.validate_views(device, input, weights, dtype, output) {
        Ok(()) => Ok(geometry),
        Err(e) => Err(e),
    }
}

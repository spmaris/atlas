use crate::numerical::{check_read, check_write};
use crate::packed_f4_rows::{check_row_count, row_bytes};
use crate::{
    BackendError, DeviceAllocation, DeviceAllocationView, DeviceAllocationViewMut, DeviceId,
    GatedProductExecutionBackend, NumericalOperand, NumericalPrimitive,
};

/// Checks a gated product of `scales.len()` rows of `features` values each.
pub fn validate_gated_product_rows<A: DeviceAllocation>(
    device: DeviceId,
    gate: &DeviceAllocationView<'_, A>,
    up: &DeviceAllocationView<'_, A>,
    features: u64,
    limit: f32,
    scales: &[f32],
    output: &DeviceAllocationViewMut<'_, A>,
) -> Result<(), BackendError> {
    let primitive = NumericalPrimitive::GatedProduct;
    let rows = match check_row_count(scales.len(), primitive) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    if !limit.is_finite() || limit < 0. || scales.iter().any(|scale| !scale.is_finite()) {
        return Err(BackendError::ExpertScalar);
    }
    let bytes = match row_bytes(rows, features, primitive) {
        Ok(0) => {
            return Err(crate::numerical::invalid(
                primitive,
                crate::NumericalGeometryFailure::ZeroDimension,
            ));
        }
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    for (view, operand) in [
        (gate, NumericalOperand::Input),
        (up, NumericalOperand::Right),
    ] {
        match check_read(device, view, bytes, 4, operand) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
    }
    check_write(device, output, bytes)
}

/// The rows as one single-row gated product after another, the reference for
/// every faster form.
#[allow(
    clippy::too_many_arguments,
    reason = "the operands of the single-row product and the backend that runs it"
)]
pub fn execute_gated_product_rows_individually<B: GatedProductExecutionBackend + ?Sized>(
    backend: &mut B,
    gate: &DeviceAllocationView<'_, B::Allocation>,
    up: &DeviceAllocationView<'_, B::Allocation>,
    features: u64,
    limit: f32,
    scales: &[f32],
    mut output: DeviceAllocationViewMut<'_, B::Allocation>,
) -> Result<(), BackendError> {
    let device = backend.device().id();
    match validate_gated_product_rows(device, gate, up, features, limit, scales, &output) {
        Ok(()) => {}
        Err(error) => return Err(error),
    }
    let bytes = features * 4;
    let mut start = 0;
    for scale in scales {
        let output_offset = output.offset() + start;
        let row = |view: &DeviceAllocationView<'_, B::Allocation>| view.offset() + start;
        let gate = match DeviceAllocationView::new(gate.allocation(), row(gate), bytes) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let up = match DeviceAllocationView::new(up.allocation(), row(up), bytes) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let target =
            match DeviceAllocationViewMut::new(output.allocation_mut(), output_offset, bytes) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
        match backend.execute_gated_product(gate, up, features, limit, Some(*scale), target) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        start += bytes;
    }
    Ok(())
}

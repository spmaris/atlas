use crate::numerical::{check_read, check_write, invalid};
use crate::{
    BackendError, DeviceAllocation, DeviceAllocationView, DeviceAllocationViewMut, DeviceId,
    NumericalGeometryFailure, NumericalOperand, NumericalPrimitive, PackedF4ExecutionBackend,
    PackedF4Geometry,
};

/// The most rows that one call of the expert row operations takes. Larger groups
/// run as several calls.
pub const MAX_EXPERT_ROWS: usize = 64;

/// Checks that a call names between one and [`MAX_EXPERT_ROWS`] rows.
pub(crate) fn check_row_count(
    rows: usize,
    primitive: NumericalPrimitive,
) -> Result<u64, BackendError> {
    if rows == 0 {
        return Err(invalid(primitive, NumericalGeometryFailure::ZeroDimension));
    }
    if rows > MAX_EXPERT_ROWS {
        return Err(invalid(primitive, NumericalGeometryFailure::RowLimit));
    }
    Ok(rows as u64)
}

/// `a * b * 4`, the bytes of that many F32 values.
pub(crate) fn row_bytes(
    a: u64,
    b: u64,
    primitive: NumericalPrimitive,
) -> Result<u64, BackendError> {
    match a
        .checked_mul(b)
        .and_then(|elements| elements.checked_mul(4))
    {
        Some(bytes) => Ok(bytes),
        None => Err(invalid(primitive, NumericalGeometryFailure::Overflow)),
    }
}

/// One packed matrix over rows chosen from a block of `input_rows` input rows.
#[derive(Clone, Copy, Debug)]
pub struct PackedF4RowsGeometry {
    product: PackedF4Geometry,
    input_rows: u64,
    values_bytes: u64,
}

impl PackedF4RowsGeometry {
    pub fn new(product: PackedF4Geometry, input_rows: u64) -> Result<Self, BackendError> {
        let primitive = NumericalPrimitive::PackedF4;
        if input_rows == 0 {
            return Err(invalid(primitive, NumericalGeometryFailure::ZeroDimension));
        }
        match row_bytes(input_rows, product.columns(), primitive) {
            Ok(values_bytes) => Ok(Self {
                product,
                input_rows,
                values_bytes,
            }),
            Err(error) => Err(error),
        }
    }
    /// The matrix and the length of one input and one output row.
    #[must_use]
    pub const fn product(self) -> PackedF4Geometry {
        self.product
    }
    #[must_use]
    pub const fn input_rows(self) -> u64 {
        self.input_rows
    }

    /// Checks every operand of one call before any work starts.
    pub fn validate<A: DeviceAllocation>(
        self,
        device: DeviceId,
        input: &PackedF4RowInput<'_, A>,
        weights: &DeviceAllocationView<'_, A>,
        scales: &DeviceAllocationView<'_, A>,
        output: &DeviceAllocationViewMut<'_, A>,
    ) -> Result<(), BackendError> {
        let primitive = NumericalPrimitive::PackedF4;
        let used = match check_row_count(input.rows.len(), primitive) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        for row in input.rows {
            if u64::from(*row) >= self.input_rows {
                return Err(BackendError::ExpertRowOutOfRange {
                    row: *row,
                    rows: self.input_rows,
                });
            }
        }
        let product = self.product;
        for (view, bytes, alignment, operand) in [
            (&input.values, self.values_bytes, 4, NumericalOperand::Input),
            (
                weights,
                product.weight_bytes(),
                1,
                NumericalOperand::Weights,
            ),
            (scales, product.scale_bytes(), 1, NumericalOperand::Scales),
        ] {
            match check_read(device, view, bytes, alignment, operand) {
                Ok(()) => {}
                Err(error) => return Err(error),
            }
        }
        if let Some(activation) = &input.activation {
            let one_row = match product.activation_scale_bytes(activation.block) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            // One row has at most as many scales as values, whose bytes fit.
            match check_read(
                device,
                &activation.scales,
                one_row * self.input_rows,
                4,
                NumericalOperand::ActivationScales,
            ) {
                Ok(()) => {}
                Err(error) => return Err(error),
            }
        }
        match row_bytes(used, product.rows(), primitive) {
            Ok(bytes) => check_write(device, output, bytes),
            Err(error) => Err(error),
        }
    }
}

/// The scales of a block of quantized rows: per row one F32 scale for every
/// `block` columns, as activation quantization of all rows at once writes them.
pub struct ActivationScaleRows<'a, A: DeviceAllocation> {
    pub scales: DeviceAllocationView<'a, A>,
    pub block: u64,
}

/// The input rows of one call: a block of consecutive rows and the numbers of
/// those to multiply, in the order of the output rows. A number may repeat.
pub struct PackedF4RowInput<'a, A: DeviceAllocation> {
    pub values: DeviceAllocationView<'a, A>,
    /// Absent for an unquantized activation.
    pub activation: Option<ActivationScaleRows<'a, A>>,
    pub rows: &'a [u32],
}

/// The call as one single-row product after another. This is the reference that
/// every faster form must equal bit for bit.
pub fn execute_packed_f4_rows_individually<B: PackedF4ExecutionBackend + ?Sized>(
    backend: &mut B,
    input: &PackedF4RowInput<'_, B::Allocation>,
    weights: &DeviceAllocationView<'_, B::Allocation>,
    scales: &DeviceAllocationView<'_, B::Allocation>,
    geometry: PackedF4RowsGeometry,
    mut output: DeviceAllocationViewMut<'_, B::Allocation>,
) -> Result<(), BackendError> {
    match geometry.validate(backend.device().id(), input, weights, scales, &output) {
        Ok(()) => {}
        Err(error) => return Err(error),
    }
    let product = geometry.product();
    let input_bytes = product.columns() * 4;
    let output_bytes = product.rows() * 4;
    let mut output_offset = output.offset();
    for row in input.rows {
        let row = u64::from(*row);
        let values = match DeviceAllocationView::new(
            input.values.allocation(),
            input.values.offset() + row * input_bytes,
            input_bytes,
        ) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let target = match DeviceAllocationViewMut::new(
            output.allocation_mut(),
            output_offset,
            output_bytes,
        ) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        output_offset += output_bytes;
        let done = match &input.activation {
            None => backend.execute_packed_f4_to_f32(
                values,
                weights.reborrow(),
                scales.reborrow(),
                product,
                target,
            ),
            Some(activation) => {
                let bytes = match product.activation_scale_bytes(activation.block) {
                    Ok(value) => value,
                    Err(error) => return Err(error),
                };
                let activation_scales = match DeviceAllocationView::new(
                    activation.scales.allocation(),
                    activation.scales.offset() + row * bytes,
                    bytes,
                ) {
                    Ok(value) => value,
                    Err(error) => return Err(error),
                };
                backend.execute_packed_f4_with_activation_scales_to_f32(
                    values,
                    activation_scales,
                    activation.block,
                    weights.reborrow(),
                    scales.reborrow(),
                    product,
                    target,
                )
            }
        };
        match done {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

use crate::numerical::{check_read, check_write};
use crate::{
    BackendError, DeviceAllocation, DeviceAllocationView, DeviceAllocationViewMut, DeviceId,
    DeviceMemoryBackend, NumericalOperand, PackedF4RowInput, PackedF4RowsGeometry,
    execute_packed_f4_rows_individually,
};
/// Row-major E2M1 low/high nibbles, E8M0 scales for each row and 32 columns.
/// F32 activation and accumulation. No activation quantization is implied.
#[derive(Clone, Copy, Debug)]
pub struct PackedF4Geometry {
    columns: u64,
    rows: u64,
    weight_bytes: u64,
    scale_bytes: u64,
    blocks: u64,
}
impl PackedF4Geometry {
    pub fn new(columns: u64, rows: u64) -> Result<Self, BackendError> {
        let invalid = || BackendError::PackedF4Geometry;
        if columns == 0 || rows == 0 || !columns.is_multiple_of(2) {
            return Err(invalid());
        }
        let elements = match columns.checked_mul(rows) {
            Some(v) if v.checked_mul(4).is_some() => v,
            _ => return Err(invalid()),
        };
        let blocks = columns.div_ceil(32);
        let scale_bytes = match rows.checked_mul(blocks) {
            Some(v) => v,
            None => return Err(invalid()),
        };
        Ok(Self {
            columns,
            rows,
            weight_bytes: elements / 2,
            scale_bytes,
            blocks,
        })
    }
    #[must_use]
    pub const fn columns(self) -> u64 {
        self.columns
    }
    #[must_use]
    pub const fn rows(self) -> u64 {
        self.rows
    }
    #[must_use]
    pub const fn weight_bytes(self) -> u64 {
        self.weight_bytes
    }
    #[must_use]
    pub const fn scale_bytes(self) -> u64 {
        self.scale_bytes
    }
    #[must_use]
    pub const fn scale_blocks(self) -> u64 {
        self.blocks
    }
    pub fn validate<A: DeviceAllocation>(
        self,
        device: DeviceId,
        x: &DeviceAllocationView<'_, A>,
        w: &DeviceAllocationView<'_, A>,
        s: &DeviceAllocationView<'_, A>,
        y: &DeviceAllocationViewMut<'_, A>,
    ) -> Result<(), BackendError> {
        for (v, n, a, operand) in [
            (x, self.columns * 4, 4, NumericalOperand::Input),
            (w, self.weight_bytes, 1, NumericalOperand::Weights),
            (s, self.scale_bytes, 1, NumericalOperand::Scales),
        ] {
            match check_read(device, v, n, a, operand) {
                Ok(()) => {}
                Err(e) => return Err(e),
            }
        }
        check_write(device, y, self.rows * 4)
    }

    pub fn activation_scale_bytes(self, activation_block: u64) -> Result<u64, BackendError> {
        if activation_block == 0
            || !activation_block.is_multiple_of(32)
            || !self.columns.is_multiple_of(activation_block)
        {
            return Err(BackendError::PackedF4Geometry);
        }
        Ok(self.columns / activation_block * 4)
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "every operand span is validated explicitly before backend work"
    )]
    pub fn validate_with_activation_scales<A: DeviceAllocation>(
        self,
        device: DeviceId,
        x: &DeviceAllocationView<'_, A>,
        activation_scales: &DeviceAllocationView<'_, A>,
        activation_block: u64,
        w: &DeviceAllocationView<'_, A>,
        s: &DeviceAllocationView<'_, A>,
        y: &DeviceAllocationViewMut<'_, A>,
    ) -> Result<(), BackendError> {
        let bytes = match self.activation_scale_bytes(activation_block) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        match check_read(
            device,
            activation_scales,
            bytes,
            4,
            NumericalOperand::ActivationScales,
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        self.validate(device, x, w, s, y)
    }
}
pub trait PackedF4ExecutionBackend: DeviceMemoryBackend {
    fn execute_packed_f4_to_f32(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        weights: DeviceAllocationView<'_, Self::Allocation>,
        scales: DeviceAllocationView<'_, Self::Allocation>,
        geometry: PackedF4Geometry,
        output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError>;
    /// The same product for a quantized activation: `input` holds E4M3-decoded
    /// values and `activation_scales` one F32 scale per `activation_block`
    /// columns (a multiple of 32 that divides the columns). Each 32-column
    /// partial is multiplied by its activation scale and then by its weight
    /// scale, left to right, before it joins the row accumulator; the
    /// activation scale of block `k` is `activation_scales[k * 32 /
    /// activation_block]`.
    #[allow(
        clippy::too_many_arguments,
        reason = "the quantized activation adds a scale span and its block to the operand list"
    )]
    fn execute_packed_f4_with_activation_scales_to_f32(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        activation_scales: DeviceAllocationView<'_, Self::Allocation>,
        activation_block: u64,
        weights: DeviceAllocationView<'_, Self::Allocation>,
        scales: DeviceAllocationView<'_, Self::Allocation>,
        geometry: PackedF4Geometry,
        output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError>;
    /// The products of one matrix with the input rows that `input.rows` lists, output
    /// row `k` from input row `input.rows[k]`. Every output bit equals that of the
    /// single-row calls above, whatever other rows the call has.
    fn execute_packed_f4_rows_to_f32(
        &mut self,
        input: PackedF4RowInput<'_, Self::Allocation>,
        weights: DeviceAllocationView<'_, Self::Allocation>,
        scales: DeviceAllocationView<'_, Self::Allocation>,
        geometry: PackedF4RowsGeometry,
        output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        execute_packed_f4_rows_individually(self, &input, &weights, &scales, geometry, output)
    }
}

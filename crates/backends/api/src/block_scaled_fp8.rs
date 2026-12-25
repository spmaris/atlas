use crate::numerical::{check_read, check_write, invalid};
use crate::{
    BackendError, DeviceAllocation, DeviceAllocationView, DeviceAllocationViewMut, DeviceId,
    DeviceMemoryBackend, NumericalGeometryFailure, NumericalOperand, NumericalPrimitive,
};
use atlas_core::Fp8BlockEdge;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BlockScaledFp8Geometry {
    in_features: u64,
    out_features: u64,
    block_edge: Fp8BlockEdge,
    scale_rows: u64,
    scale_columns: u64,
    weight_bytes: u64,
    scale_bytes: u64,
    input_bytes: u64,
    output_bytes: u64,
}

impl BlockScaledFp8Geometry {
    /// A product whose weights share one scale per 128x128 block.
    pub fn new(in_features: u64, out_features: u64) -> Result<Self, BackendError> {
        Self::with_block_edge(in_features, out_features, Fp8BlockEdge::Edge128)
    }

    /// [`Self::new`] with an explicit edge of the scale blocks.
    pub fn with_block_edge(
        in_features: u64,
        out_features: u64,
        block_edge: Fp8BlockEdge,
    ) -> Result<Self, BackendError> {
        let primitive = NumericalPrimitive::BlockScaledFp8Linear;
        if in_features == 0 || out_features == 0 {
            return Err(invalid(primitive, NumericalGeometryFailure::ZeroDimension));
        }
        let overflow = || invalid(primitive, NumericalGeometryFailure::Overflow);
        let weight_bytes = match in_features.checked_mul(out_features) {
            Some(value) => value,
            None => return Err(overflow()),
        };
        let input_bytes = match in_features.checked_mul(4) {
            Some(value) => value,
            None => return Err(overflow()),
        };
        let output_bytes = match out_features.checked_mul(4) {
            Some(value) => value,
            None => return Err(overflow()),
        };
        let edge = u64::from(block_edge.get());
        let scale_rows = out_features.div_ceil(edge);
        let scale_columns = in_features.div_ceil(edge);
        // Both factors are at most the weight element count, so this cannot
        // overflow once `weight_bytes` did not.
        let scale_bytes = scale_rows * scale_columns;
        Ok(Self {
            in_features,
            out_features,
            block_edge,
            scale_rows,
            scale_columns,
            weight_bytes,
            scale_bytes,
            input_bytes,
            output_bytes,
        })
    }
    #[must_use]
    pub const fn in_features(self) -> u64 {
        self.in_features
    }
    #[must_use]
    pub const fn out_features(self) -> u64 {
        self.out_features
    }
    /// Edge of the square blocks that share one weight scale, which is also the
    /// number of input values that share one activation scale.
    #[must_use]
    pub const fn block_edge(self) -> Fp8BlockEdge {
        self.block_edge
    }
    #[must_use]
    pub const fn scale_rows(self) -> u64 {
        self.scale_rows
    }
    #[must_use]
    pub const fn scale_columns(self) -> u64 {
        self.scale_columns
    }
    #[must_use]
    pub const fn input_bytes(self) -> u64 {
        self.input_bytes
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
    pub const fn output_bytes(self) -> u64 {
        self.output_bytes
    }

    pub fn validate<A: DeviceAllocation>(
        self,
        device: DeviceId,
        input: &DeviceAllocationView<'_, A>,
        weights: &DeviceAllocationView<'_, A>,
        scales: &DeviceAllocationView<'_, A>,
        output: &DeviceAllocationViewMut<'_, A>,
    ) -> Result<(), BackendError> {
        for (view, bytes, alignment, operand) in [
            (input, self.input_bytes, 4, NumericalOperand::Input),
            (weights, self.weight_bytes, 1, NumericalOperand::Weights),
            (scales, self.scale_bytes, 1, NumericalOperand::Scales),
        ] {
            match check_read(device, view, bytes, alignment, operand) {
                Ok(()) => {}
                Err(error) => return Err(error),
            }
        }
        check_write(device, output, self.output_bytes)
    }

    #[must_use]
    pub const fn activation_scale_bytes(self) -> u64 {
        self.scale_columns * 4
    }

    pub fn validate_with_activation_scales<A: DeviceAllocation>(
        self,
        device: DeviceId,
        input: &DeviceAllocationView<'_, A>,
        activation_scales: &DeviceAllocationView<'_, A>,
        weights: &DeviceAllocationView<'_, A>,
        scales: &DeviceAllocationView<'_, A>,
        output: &DeviceAllocationViewMut<'_, A>,
    ) -> Result<(), BackendError> {
        match check_read(
            device,
            activation_scales,
            self.activation_scale_bytes(),
            4,
            NumericalOperand::ActivationScales,
        ) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        self.validate(device, input, weights, scales, output)
    }
}

/// Bias-free single-token block-scaled FP8 matrix-vector product with F32
/// activations. For each output row, each k-block as
/// wide as the geometry's block edge forms an F32
/// partial sum in ascending k from `x[k] * decode(w[row, k])`; the partial is
/// then multiplied by the UE8M0 scale of its block and added to the row
/// accumulator, blocks ascending. Plain F32 multiplication and addition, never
/// fused.
pub trait BlockScaledFp8LinearBackend: DeviceMemoryBackend {
    fn execute_block_scaled_fp8_linear_to_f32(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        weights: DeviceAllocationView<'_, Self::Allocation>,
        scales: DeviceAllocationView<'_, Self::Allocation>,
        geometry: BlockScaledFp8Geometry,
        output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError>;
    /// The same product for a quantized activation: `input` holds E4M3-decoded
    /// values and `activation_scales` one F32 scale per K block. Each
    /// block partial is multiplied by `activation_scale * weight_scale` (that
    /// product first, as the reference kernel's `Scale_C`) and added to the row
    /// accumulator.
    fn execute_block_scaled_fp8_linear_with_activation_scales_to_f32(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        activation_scales: DeviceAllocationView<'_, Self::Allocation>,
        weights: DeviceAllocationView<'_, Self::Allocation>,
        scales: DeviceAllocationView<'_, Self::Allocation>,
        geometry: BlockScaledFp8Geometry,
        output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError>;
}

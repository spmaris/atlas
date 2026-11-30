use crate::numerical::{check_read, check_write, invalid};
use crate::{
    BackendError, DeviceAllocation, DeviceAllocationView, DeviceAllocationViewMut, DeviceId,
    DeviceMemoryBackend, NumericalGeometryFailure, NumericalOperand, NumericalPrimitive,
};

const BLOCK: u64 = 128;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BlockScaledFp8Geometry {
    in_features: u64,
    out_features: u64,
    scale_rows: u64,
    scale_columns: u64,
    weight_bytes: u64,
    scale_bytes: u64,
    input_bytes: u64,
    output_bytes: u64,
}

impl BlockScaledFp8Geometry {
    pub fn new(in_features: u64, out_features: u64) -> Result<Self, BackendError> {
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
        let scale_rows = out_features.div_ceil(BLOCK);
        let scale_columns = in_features.div_ceil(BLOCK);
        // Both factors are at most the weight element count, so this cannot
        // overflow once `weight_bytes` did not.
        let scale_bytes = scale_rows * scale_columns;
        Ok(Self {
            in_features,
            out_features,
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

    pub(crate) fn validate<A: DeviceAllocation>(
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

    pub(crate) fn validate_with_activation_scales<A: DeviceAllocation>(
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
/// activations. For each output row, each 128-wide k-block forms an F32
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
    /// values and `activation_scales` one F32 scale per 128-wide K block. Each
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
    fn synchronize_block_scaled_fp8_linear(&mut self) -> Result<(), BackendError>;
}

/// E4M3 (sign, 4-bit exponent with bias 7, 3-bit mantissa, subnormals, no
/// infinities): `0x7f` and `0xff` are NaN, the largest finite magnitude is 448.
pub(crate) fn decode_e4m3(code: u8) -> f32 {
    if code & 0x7f == 0x7f {
        return f32::NAN;
    }
    let exponent = u32::from(code >> 3) & 15;
    let mantissa = u32::from(code & 7);
    let sign = u32::from(code & 0x80) << 24;
    if exponent == 0 {
        // mantissa/8 * 2^-6, exact in f32 (2^-9 is f32 bit pattern 0x3b000000).
        let magnitude = mantissa as f32 * f32::from_bits(0x3b00_0000);
        f32::from_bits(magnitude.to_bits() | sign)
    } else {
        f32::from_bits(sign | ((exponent + 120) << 23) | (mantissa << 20))
    }
}

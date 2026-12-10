use crate::numerical::{
    NumericalGeometryFailure, NumericalPrimitive, check_reads, check_write, invalid, span_bytes,
};
use crate::{
    BackendError, DeviceAllocation, DeviceAllocationView, DeviceAllocationViewMut, DeviceId,
    DeviceMemoryBackend, NumericalOperand,
};
use atlas_core::ActivationPrecision;

/// Columns covered by one E4M3 block scale.
pub const E2M1_BLOCK: u64 = 16;
/// Lane accumulators the blocks of a row are distributed over.
pub const E2M1_LANES: usize = 8;

/// Single-token product of an F32 input with a row range of a 4-bit expert
/// matrix: E2M1 nibbles (low nibble is the even column), one E4M3 (FN) scale
/// byte per 16 columns and one F32 tensor scale. Per output row, in `f32`,
/// never fused:
///
/// 1. `s_eff[b] = fl32(E4M3[scale[b]] * tensor_scale)`;
/// 2. `p[b]` is the left-to-right sum, from `+0.0`, of `E2M1[code] * x[k]`
///    over the 16 columns of block `b`;
/// 3. lane `j = b % 8` (accumulators from `+0.0`) does
///    `a_j = a_j + fl32(s_eff[b] * p[b])` in increasing `b`;
/// 4. `y = ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7))`, rounded to BF16
///    (ties to even) under `ActivationPrecision::Bf16`.
///
/// The CPU and ROCm backends and the oracle implement exactly this
/// definition, so they agree bit for bit. `input_features` must be a multiple
/// of 16.
pub trait BlockScaledE2m1LinearBackend: DeviceMemoryBackend {
    #[allow(
        clippy::too_many_arguments,
        reason = "the operation is the explicit geometry plus its operand views"
    )]
    fn execute_block_scaled_e2m1_linear(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        codes: DeviceAllocationView<'_, Self::Allocation>,
        block_scales: DeviceAllocationView<'_, Self::Allocation>,
        tensor_scale: DeviceAllocationView<'_, Self::Allocation>,
        input_features: u64,
        output_features: u64,
        precision: ActivationPrecision,
        output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError>;
}

/// Checks the exact byte length of every view (`input` K * 4, `codes`
/// N * K / 2, `block_scales` N * K / 16, `tensor_scale` 4, `output` N * 4), the
/// device, and `K % 16 == 0`.
#[allow(
    clippy::too_many_arguments,
    reason = "the operation is the explicit geometry plus its operand views"
)]
pub fn validate_block_scaled_e2m1_linear<A: DeviceAllocation>(
    device: DeviceId,
    input: &DeviceAllocationView<'_, A>,
    codes: &DeviceAllocationView<'_, A>,
    block_scales: &DeviceAllocationView<'_, A>,
    tensor_scale: &DeviceAllocationView<'_, A>,
    input_features: u64,
    output_features: u64,
    output: &DeviceAllocationViewMut<'_, A>,
) -> Result<(), BackendError> {
    let primitive = NumericalPrimitive::BlockScaledE2m1Linear;
    let input_bytes = match span_bytes(&[input_features], 4, primitive) {
        Ok(v) => v,
        Err(e) => return Err(e),
    };
    if !input_features.is_multiple_of(E2M1_BLOCK) {
        return Err(invalid(primitive, NumericalGeometryFailure::Block));
    }
    let code_bytes = match span_bytes(&[output_features, input_features / 2], 1, primitive) {
        Ok(v) => v,
        Err(e) => return Err(e),
    };
    let scale_bytes = match span_bytes(
        &[output_features, input_features / E2M1_BLOCK],
        1,
        primitive,
    ) {
        Ok(v) => v,
        Err(e) => return Err(e),
    };
    let output_bytes = match span_bytes(&[output_features], 4, primitive) {
        Ok(v) => v,
        Err(e) => return Err(e),
    };
    match check_reads(
        device,
        &[
            (input, input_bytes, 4, NumericalOperand::Input),
            (codes, code_bytes, 1, NumericalOperand::Weights),
            (block_scales, scale_bytes, 1, NumericalOperand::Scales),
            (tensor_scale, 4, 4, NumericalOperand::Scale),
        ],
    ) {
        Ok(()) => {}
        Err(e) => return Err(e),
    }
    check_write(device, output, output_bytes)
}

use crate::numerical::{
    NumericalGeometryFailure, NumericalPrimitive, check_mut, check_read, check_reads, f32_bytes,
    invalid, span_bytes,
};
use crate::{
    BackendError, DeviceAllocation, DeviceAllocationView, DeviceAllocationViewMut, DeviceId,
    DeviceMemoryBackend, E2M1_BLOCK, NumericalOperand,
};
use atlas_core::ActivationPrecision;

/// Most experts one fused call accepts.
pub const MAX_PACKED_ROUTED_EXPERTS: usize = 16;

/// The three stored members of one packed `[rows, cols]` matrix: E2M1 codes
/// (`rows * cols / 2` bytes), E4M3 block scales (`rows * cols / 16` bytes) and
/// the F32 tensor scale (4 bytes), exactly as `BlockScaledE2m1LinearBackend`
/// takes them.
pub struct PackedMatrixViews<'a, A: DeviceAllocation> {
    pub codes: DeviceAllocationView<'a, A>,
    pub block_scales: DeviceAllocationView<'a, A>,
    pub tensor_scale: DeviceAllocationView<'a, A>,
}

/// One packed routed expert: the fused gate-up matrix `[2 * intermediate,
/// hidden]` (gate rows first) and the down matrix `[hidden, intermediate]`.
pub struct PackedExpertViews<'a, A: DeviceAllocation> {
    pub gate_up: PackedMatrixViews<'a, A>,
    pub down: PackedMatrixViews<'a, A>,
}

/// Every selected routed expert of one token in a fixed number of launches.
/// The result is bit-equal to this sequence over the experts in slice order,
/// with `r` the rounding of `precision` (BF16 ties to even, or the identity)
/// and `E2M1(rows, x)` the `BlockScaledE2m1LinearBackend` product:
///
/// ```text
/// acc = +0.0 for each of the `hidden` rows
/// for expert e with router weight w_e:
///     gate[i] = E2M1(gate_up rows 0..I, input)[i]
///     up[i]   = E2M1(gate_up rows I..2I, input)[i]
///     act[i]  = r(r(silu(gate[i])) * up[i])
///     c[j]    = E2M1(down rows 0..H, act)[j]
///     acc[j]  = r(acc[j] + r(c[j] * w_e))
/// output = acc
/// ```
///
/// `input` is `hidden` F32, `activation` is scratch for `experts.len() *
/// intermediate` F32 (left holding every expert's `act`), and `output` is
/// `hidden` F32, written in full. The caller passes the experts in ascending
/// id order, which is the order the sum accumulates in. 1 to
/// `MAX_PACKED_ROUTED_EXPERTS` experts, one finite router weight each, and
/// `hidden` and `intermediate` multiples of 16.
pub trait PackedRoutedExpertsBackend: DeviceMemoryBackend {
    #[allow(
        clippy::too_many_arguments,
        reason = "the operation is the explicit geometry plus its operand views"
    )]
    fn execute_packed_routed_experts(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        experts: &[PackedExpertViews<'_, Self::Allocation>],
        router_weights: &[f32],
        hidden: u64,
        intermediate: u64,
        precision: ActivationPrecision,
        activation: DeviceAllocationViewMut<'_, Self::Allocation>,
        output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError>;
}

const PRIMITIVE: NumericalPrimitive = NumericalPrimitive::PackedRoutedExperts;

fn check_matrix<A: DeviceAllocation>(
    device: DeviceId,
    matrix: &PackedMatrixViews<'_, A>,
    rows: u64,
    cols: u64,
) -> Result<(), BackendError> {
    let code_bytes = match span_bytes(&[rows, cols / 2], 1, PRIMITIVE) {
        Ok(v) => v,
        Err(e) => return Err(e),
    };
    let scale_bytes = match span_bytes(&[rows, cols / E2M1_BLOCK], 1, PRIMITIVE) {
        Ok(v) => v,
        Err(e) => return Err(e),
    };
    check_reads(
        device,
        &[
            (&matrix.codes, code_bytes, 1, NumericalOperand::Weights),
            (
                &matrix.block_scales,
                scale_bytes,
                1,
                NumericalOperand::Scales,
            ),
            (&matrix.tensor_scale, 4, 4, NumericalOperand::Scale),
        ],
    )
}

/// Checks the expert count (1 to `MAX_PACKED_ROUTED_EXPERTS`, one finite
/// router weight each), `hidden` and `intermediate` multiples of 16, the exact
/// byte length of every view (`input` H * 4, per expert gate-up codes
/// 2I * H / 2, scales 2I * H / 16, down codes H * I / 2, scales H * I / 16,
/// tensor scales 4, `activation` experts * I * 4, `output` H * 4) and the
/// device.
#[allow(
    clippy::too_many_arguments,
    reason = "the operation is the explicit geometry plus its operand views"
)]
pub fn validate_packed_routed_experts<A: DeviceAllocation>(
    device: DeviceId,
    input: &DeviceAllocationView<'_, A>,
    experts: &[PackedExpertViews<'_, A>],
    router_weights: &[f32],
    hidden: u64,
    intermediate: u64,
    activation: &DeviceAllocationViewMut<'_, A>,
    output: &DeviceAllocationViewMut<'_, A>,
) -> Result<(), BackendError> {
    if experts.is_empty()
        || experts.len() > MAX_PACKED_ROUTED_EXPERTS
        || experts.len() != router_weights.len()
    {
        return Err(invalid(PRIMITIVE, NumericalGeometryFailure::ExpertCount));
    }
    if router_weights.iter().any(|w| !w.is_finite()) {
        return Err(BackendError::ExpertScalar);
    }
    let input_bytes = match f32_bytes(hidden, PRIMITIVE) {
        Ok(v) => v,
        Err(e) => return Err(e),
    };
    let inter_bytes = match f32_bytes(intermediate, PRIMITIVE) {
        Ok(v) => v,
        Err(e) => return Err(e),
    };
    if !hidden.is_multiple_of(E2M1_BLOCK) || !intermediate.is_multiple_of(E2M1_BLOCK) {
        return Err(invalid(PRIMITIVE, NumericalGeometryFailure::Block));
    }
    let activation_bytes = match inter_bytes.checked_mul(experts.len() as u64) {
        Some(v) => v,
        None => return Err(invalid(PRIMITIVE, NumericalGeometryFailure::Overflow)),
    };
    let gate_up_rows = match intermediate.checked_mul(2) {
        Some(v) => v,
        None => return Err(invalid(PRIMITIVE, NumericalGeometryFailure::Overflow)),
    };
    match check_read(device, input, input_bytes, 4, NumericalOperand::Input) {
        Ok(()) => {}
        Err(e) => return Err(e),
    }
    for expert in experts {
        match check_matrix(device, &expert.gate_up, gate_up_rows, hidden) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        match check_matrix(device, &expert.down, hidden, intermediate) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
    }
    match check_mut(
        device,
        activation,
        activation_bytes,
        NumericalOperand::State,
    ) {
        Ok(()) => {}
        Err(e) => return Err(e),
    }
    check_mut(device, output, input_bytes, NumericalOperand::Output)
}

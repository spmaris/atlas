use crate::numerical::{
    NumericalGeometryFailure, NumericalPrimitive, check_mut, check_read, check_reads, f32_bytes,
    invalid, span_bytes,
};
use crate::{
    BackendError, DeviceAllocation, DeviceAllocationView, DeviceAllocationViewMut, DeviceId,
    DeviceMemoryBackend, E2M1_BLOCK, NumericalOperand, RoutedMoeRows, RoutedMoeRowsMut,
};
use atlas_core::{ActivationPrecision, LinearArithmetic};

/// Most experts one fused call accepts.
pub const MAX_PACKED_ROUTED_EXPERTS: usize = 16;

/// Rows from which `execute_routed_experts_rows` is worth giving its large
/// scratch in `LinearArithmetic::Precise`.
pub const LARGE_ROUTED_ROWS: usize = 64;
/// The same in `LinearArithmetic::Fast`, whose kernels win from fewer rows.
pub const FAST_LARGE_ROUTED_ROWS: usize = 17;
/// Most rows `execute_routed_experts_rows` takes that scratch with in
/// `LinearArithmetic::Precise`.
pub const MAX_LARGE_ROUTED_ROWS: usize = 512;
/// The same in `LinearArithmetic::Fast`.
pub const MAX_FAST_LARGE_ROUTED_ROWS: usize = 1024;

/// Rows from which a call in `arithmetic` is worth its large scratch.
#[must_use]
pub const fn large_routed_rows(arithmetic: LinearArithmetic) -> usize {
    match arithmetic {
        LinearArithmetic::Precise => LARGE_ROUTED_ROWS,
        LinearArithmetic::Fast => FAST_LARGE_ROUTED_ROWS,
    }
}

/// Most rows a call in `arithmetic` takes the large scratch with.
#[must_use]
pub const fn max_large_routed_rows(arithmetic: LinearArithmetic) -> usize {
    match arithmetic {
        LinearArithmetic::Precise => MAX_LARGE_ROUTED_ROWS,
        LinearArithmetic::Fast => MAX_FAST_LARGE_ROUTED_ROWS,
    }
}

/// Bytes of the large scratch of `execute_routed_experts_rows` for `top_k`
/// experts of width `hidden` in calls of up to `rows` rows: per slot one output
/// contribution and three words of grouping, per row three device pointers.
/// The same for every `rows` up to `MAX_LARGE_ROUTED_ROWS`, so that a small call
/// has room for the kernels a larger one runs.
#[must_use]
pub const fn large_routed_scratch_bytes(top_k: usize, hidden: u64, rows: usize) -> Option<u64> {
    let rows = match rows > MAX_LARGE_ROUTED_ROWS {
        true => rows as u64,
        false => MAX_LARGE_ROUTED_ROWS as u64,
    };
    let Some(slot) = hidden.checked_mul(4) else {
        return None;
    };
    let Some(slot) = slot.checked_add(12) else {
        return None;
    };
    let Some(slots) = rows.checked_mul(top_k as u64) else {
        return None;
    };
    let Some(bytes) = slots.checked_mul(slot) else {
        return None;
    };
    bytes.checked_add(rows * 24 + 64)
}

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

    /// `execute_packed_routed_experts` for several tokens at once: token `n`
    /// reads `inputs[n]`, takes the next `counts[n]` entries of `experts` and
    /// `router_weights`, and writes `activations[n]` and `outputs[n]`; bit-equal
    /// to one call per token in order, which the default makes.
    #[allow(
        clippy::too_many_arguments,
        reason = "the operation is the explicit geometry plus its operand views"
    )]
    fn execute_packed_routed_experts_rows(
        &mut self,
        inputs: &[DeviceAllocationView<'_, Self::Allocation>],
        experts: &[PackedExpertViews<'_, Self::Allocation>],
        counts: &[usize],
        router_weights: &[f32],
        hidden: u64,
        intermediate: u64,
        precision: ActivationPrecision,
        activations: &mut [DeviceAllocationViewMut<'_, Self::Allocation>],
        outputs: &mut [DeviceAllocationViewMut<'_, Self::Allocation>],
    ) -> Result<(), BackendError> {
        if !rows_consistent(inputs.len(), experts.len(), counts, router_weights.len())
            || activations.len() != inputs.len()
            || outputs.len() != inputs.len()
        {
            return Err(invalid(PRIMITIVE, NumericalGeometryFailure::SegmentCount));
        }
        let mut first = 0;
        for (((input, count), activation), output) in inputs
            .iter()
            .zip(counts)
            .zip(activations.iter_mut())
            .zip(outputs.iter_mut())
        {
            let last = first + count;
            self.execute_packed_routed_experts(
                input.reborrow(),
                &experts[first..last],
                &router_weights[first..last],
                hidden,
                intermediate,
                precision,
                activation.reborrow(),
                output.reborrow(),
            )?;
            first = last;
        }
        Ok(())
    }

    /// A device table of `experts` (every routing candidate, in candidate
    /// order) for `execute_routed_experts_rows` with `top_k` experts per
    /// token, or `None` when the backend has no device routing for them.
    fn packed_expert_table(
        &mut self,
        experts: &[PackedExpertViews<'_, Self::Allocation>],
        hidden: u64,
        intermediate: u64,
        top_k: usize,
    ) -> Result<Option<PackedExpertTable<Self::Allocation>>, BackendError> {
        let _ = (experts, hidden, intermediate, top_k);
        Ok(None)
    }

    /// Routes each token's `table.candidates` F32 logits (row `n` at
    /// `logits[n * candidates..]`) exactly as the runtime's host selection
    /// does: softmax with the exponential rounded from f64, the `top_k` most
    /// probable experts with ties to the lower id, weights renormalised by
    /// their sum in rank order and rounded to BF16. Then runs
    /// `execute_packed_routed_experts_rows` on those experts in ascending id
    /// order. `selection` is scratch for `inputs.len() * top_k` expert ids
    /// and as many weights; `activations[n]` takes `top_k * intermediate`
    /// F32 values. With `scratch`, at least `large_routed_scratch_bytes` long and at
    /// most `max_large_routed_rows` rows, the backend may run the experts
    /// grouped by expert across the rows, with the same bits; in
    /// `LinearArithmetic::Fast` with BF16 activations it may then use fast
    /// kernels, whose bits differ but do not depend on the other rows, and
    /// leave `activations` as they were.
    #[allow(
        clippy::too_many_arguments,
        reason = "the operation is the explicit geometry plus its operand views"
    )]
    fn execute_routed_experts_rows(
        &mut self,
        logits: DeviceAllocationView<'_, Self::Allocation>,
        table: &PackedExpertTable<Self::Allocation>,
        top_k: usize,
        inputs: &[DeviceAllocationView<'_, Self::Allocation>],
        hidden: u64,
        intermediate: u64,
        precision: ActivationPrecision,
        selection: DeviceAllocationViewMut<'_, Self::Allocation>,
        activations: &mut [DeviceAllocationViewMut<'_, Self::Allocation>],
        outputs: &mut [DeviceAllocationViewMut<'_, Self::Allocation>],
        scratch: Option<DeviceAllocationViewMut<'_, Self::Allocation>>,
    ) -> Result<(), BackendError> {
        let _ = (
            logits,
            table,
            top_k,
            inputs,
            hidden,
            intermediate,
            precision,
            selection,
            activations,
            outputs,
            scratch,
        );
        Err(BackendError::UnsupportedPrimitive {
            primitive: PRIMITIVE,
        })
    }

    /// One token's routed experts selected and run on the device: routes the
    /// `table.candidates` F32 `logits` as `execute_routed_experts_rows` does,
    /// then runs `execute_packed_routed_experts` on the `top_k` experts in
    /// ascending id order. `selection` is scratch for `top_k` ids and as many
    /// weights, `activation` for `top_k * intermediate` F32 and `output` takes
    /// `hidden` F32. With `selected` the `selection` already holds the ids and
    /// weights `execute_sequential_linear_group_routed` left, nothing is routed
    /// and `logits` is not read. `Ok(false)` means the backend cannot run this geometry
    /// or table that way; nothing was launched and no operand was touched.
    #[allow(
        clippy::too_many_arguments,
        reason = "the operation is the explicit geometry plus its operand views"
    )]
    fn execute_routed_experts_device(
        &mut self,
        logits: DeviceAllocationView<'_, Self::Allocation>,
        table: &PackedExpertTable<Self::Allocation>,
        top_k: usize,
        input: DeviceAllocationView<'_, Self::Allocation>,
        hidden: u64,
        intermediate: u64,
        precision: ActivationPrecision,
        selected: bool,
        selection: DeviceAllocationViewMut<'_, Self::Allocation>,
        activation: DeviceAllocationViewMut<'_, Self::Allocation>,
        output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<bool, BackendError> {
        let _ = (
            logits,
            table,
            top_k,
            input,
            hidden,
            intermediate,
            precision,
            selected,
            selection,
            activation,
            output,
        );
        Ok(false)
    }

    /// A whole sparse-MoE step of several rows: router, `execute_routed_experts_rows`, the shared
    /// expert's linears and `execute_glu_linear_gated_add_rows`, bit-equal to those calls made one
    /// after another. A backend that implements it may overlap the parts that do not depend on
    /// each other. `Ok(false)` means it has no such path for this geometry; nothing was launched
    /// and no operand was touched.
    fn execute_routed_moe_rows(
        &mut self,
        operands: RoutedMoeRows<'_, Self::Allocation>,
        targets: RoutedMoeRowsMut<'_, Self::Allocation>,
    ) -> Result<bool, BackendError> {
        let _ = (operands, targets);
        Ok(false)
    }
}

/// A device table of every routing candidate's packed expert, built once per
/// layer by `packed_expert_table`. `allocation` belongs to the caller, who
/// releases it; `flags` is backend-specific.
pub struct PackedExpertTable<A> {
    pub allocation: A,
    pub candidates: usize,
    pub flags: u32,
}

/// Whether `counts` gives every one of `rows` tokens at least one expert and
/// together covers exactly `experts` experts and router weights.
#[must_use]
pub fn rows_consistent(rows: usize, experts: usize, counts: &[usize], weights: usize) -> bool {
    rows > 0
        && counts.len() == rows
        && counts.iter().all(|c| *c > 0)
        && counts.iter().try_fold(0usize, |a, c| a.checked_add(*c)) == Some(experts)
        && weights == experts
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

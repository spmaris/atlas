use super::packed_routed_experts::TABLE_ENTRY_BYTES;
use super::qwen4_linear::raw_segments;
use super::qwen4_linear::{bf16, dtype_code, scales_source};
use super::*;
use atlas_backend::implementer::numerical::{check_mut, check_read};
use atlas_backend::implementer::qwen4::{
    validate_sequential_linear, validate_sequential_linear_group,
};
use atlas_backend::{MAX_ROUTED_MOE_ROWS, RoutedMoeRows, RoutedMoeRowsMut, StoredMatrix};

type Operand<'a> = StoredMatrix<'a, RocmAllocation>;
type Target<'a> = DeviceAllocationViewMut<'a, RocmAllocation>;

const fn geometry(reason: NumericalGeometryFailure) -> BackendError {
    BackendError::NumericalGeometry {
        primitive: Primitive::PackedRoutedExperts,
        reason,
    }
}

fn product(a: u64, b: u64) -> Result<u64, BackendError> {
    a.checked_mul(b)
        .ok_or_else(|| geometry(NumericalGeometryFailure::Overflow))
}

fn segment<'t>(
    matrix: &Operand<'t>,
    output_features: u64,
    output: &'t mut Target<'_>,
) -> SequentialLinearSegment<'t, RocmAllocation> {
    SequentialLinearSegment {
        weights: matrix.weights.reborrow(),
        row_scales: matrix
            .row_scales
            .as_ref()
            .map(DeviceAllocationView::reborrow),
        output_features,
        output: output.reborrow(),
    }
}

/// Device pointers and byte offsets of one writable span per row.
fn targets_of(
    views: &mut [Target<'_>],
) -> Result<(Vec<*mut std::ffi::c_void>, Vec<u64>), BackendError> {
    let offsets = views.iter().map(|view| view.offset()).collect();
    let mut pointers = Vec::with_capacity(views.len());
    for view in views {
        pointers.push(destination(view)?);
    }
    Ok((pointers, offsets))
}

/// `PackedRoutedExpertsBackend::execute_routed_moe_rows`: `Ok(false)` when the native entry reports
/// before launching that the merged kernels do not apply.
pub(super) fn run(
    memory: &mut RocmDeviceMemory,
    x: &RoutedMoeRows<'_, RocmAllocation>,
    mut y: RoutedMoeRowsMut<'_, RocmAllocation>,
) -> Result<bool, BackendError> {
    let rows = x.inputs.len();
    if !(2..=MAX_ROUTED_MOE_ROWS).contains(&rows)
        || x.down.dtype != atlas_core::StoredDType::I8
        || x.gate.dtype != x.up.dtype
    {
        return Ok(false);
    }
    let lists = [&y.gates, &y.ups, &y.gate_logits, &y.activations, &y.outputs];
    let (Ok(rows32), Ok(k), Ok(candidates)) = (
        u32::try_from(rows),
        u32::try_from(x.top_k),
        u32::try_from(x.table.candidates),
    ) else {
        return Err(geometry(NumericalGeometryFailure::SegmentCount));
    };
    if lists.iter().any(|list| list.len() != rows)
        || x.top_k == 0
        || x.top_k > atlas_backend::MAX_PACKED_ROUTED_EXPERTS
        || x.table.candidates < x.top_k
    {
        return Err(geometry(NumericalGeometryFailure::SegmentCount));
    }
    if x.hidden == 0
        || x.intermediate == 0
        || !x.hidden.is_multiple_of(E2M1_BLOCK)
        || !x.intermediate.is_multiple_of(E2M1_BLOCK)
    {
        return Err(geometry(NumericalGeometryFailure::Block));
    }
    let device = memory.device.id();
    let hidden_bytes = product(x.hidden, 4)?;
    let activation_bytes = product(x.intermediate, u64::from(k) * 4)?;
    let logits_row = u64::from(candidates) * 4;
    let table = DeviceAllocationView::new(
        &x.table.allocation,
        0,
        u64::from(candidates) * TABLE_ENTRY_BYTES,
    )?;
    check_read(device, &table, table.length(), 8, NumericalOperand::Weights)?;
    check_mut(
        device,
        &y.logits,
        logits_row * u64::from(rows32),
        NumericalOperand::Scores,
    )?;
    check_mut(
        device,
        &y.selection,
        u64::from(rows32) * u64::from(k) * 8,
        NumericalOperand::State,
    )?;
    let logits_offset = y.logits.offset();
    let (mut inputs, mut input_offsets) = (Vec::with_capacity(rows), Vec::with_capacity(rows));
    let (mut router, mut gate_up, mut logit) = (Vec::new(), Vec::new(), Vec::new());
    for (n, input) in x.inputs.iter().enumerate() {
        check_read(device, input, hidden_bytes, 4, NumericalOperand::Input)?;
        inputs.push(source(input)?);
        input_offsets.push(input.offset());
        let mut scores = DeviceAllocationViewMut::new(
            y.logits.allocation_mut(),
            logits_offset + n as u64 * logits_row,
            logits_row,
        )?;
        let mut group = [segment(&x.router, u64::from(candidates), &mut scores)];
        validate_sequential_linear_group(device, input, &group, x.hidden, x.router.dtype)?;
        router.extend(raw_segments(&mut group)?);
        let mut group = [
            segment(&x.gate, x.shared_width, &mut y.gates[n]),
            segment(&x.up, x.shared_width, &mut y.ups[n]),
        ];
        validate_sequential_linear_group(device, input, &group, x.hidden, x.gate.dtype)?;
        gate_up.extend(raw_segments(&mut group)?);
        let mut group = [segment(&x.logit, 1, &mut y.gate_logits[n])];
        validate_sequential_linear_group(device, input, &group, x.hidden, x.logit.dtype)?;
        logit.extend(raw_segments(&mut group)?);
        validate_sequential_linear(
            device,
            &y.gates[n].as_view(),
            &x.down.weights,
            x.down.row_scales.as_ref(),
            x.shared_width,
            x.hidden,
            x.down.dtype,
            &y.outputs[n],
        )?;
        check_mut(
            device,
            &y.activations[n],
            activation_bytes,
            NumericalOperand::State,
        )?;
        check_mut(
            device,
            &y.outputs[n],
            hidden_bytes,
            NumericalOperand::Output,
        )?;
    }
    let (activations, activation_offsets) = targets_of(&mut y.activations)?;
    let (outputs, output_offsets) = targets_of(&mut y.outputs)?;
    let (down_scales, down_scales_offset) = scales_source(x.down.row_scales.as_ref())?;
    let scratch_bytes = product(product(x.shared_width, 4)?, u64::from(rows32))?;
    let (scratch, scratch_bytes) = memory.scratch(scratch_bytes)?;
    let selection_offset = y.selection.offset();
    let routed = ffi::RoutedRowsV1 {
        logits: destination(&mut y.logits)?.cast_const(),
        logits_offset,
        table: source(&table)?,
        table_offset: 0,
        selection: destination(&mut y.selection)?,
        selection_offset,
        inputs: inputs.as_ptr(),
        input_offsets: input_offsets.as_ptr(),
        activations: activations.as_ptr(),
        activation_offsets: activation_offsets.as_ptr(),
        outputs: outputs.as_ptr(),
        output_offsets: output_offsets.as_ptr(),
        hidden: x.hidden,
        intermediate: x.intermediate,
        candidates,
        top_k: k,
        flags: x.table.flags,
        rows: rows32,
        bf16_rounding: bf16(x.precision),
    };
    let linears = ffi::MoeLinearsV1 {
        router: router.as_ptr(),
        gate_up: gate_up.as_ptr(),
        logit: logit.as_ptr(),
        down: source(&x.down.weights)?,
        down_offset: x.down.weights.offset(),
        down_scales,
        down_scales_offset,
        scratch,
        scratch_bytes,
        shared_width: x.shared_width,
        router_dtype: dtype_code(x.router.dtype)?,
        gate_up_dtype: dtype_code(x.gate.dtype)?,
        logit_dtype: dtype_code(x.logit.dtype)?,
        parallel: parallel_flag(memory.summation),
    };
    bind_device(memory.ordinal)?;
    // SAFETY: every operand is validated on the bound device at its exact length. All writable
    // spans are distinct exclusive borrows (the scratch is the backend's own), so no launch of
    // the overlapped region writes what another one touches; the segment and pointer vectors
    // outlive the call and the table's groups are resident while it runs.
    let value = unsafe { ffi::atlas_hip_qwen4_moe_rows_v1(&raw const routed, &raw const linears) };
    // The native entry returns -1 before launching anything when the merged path does not apply.
    if value == -1 {
        return Ok(false);
    }
    status(Primitive::PackedRoutedExperts, Stage::Execute, value).map(|()| true)
}

unsafe extern "C" {
    fn atlas_hip_qwen4_moe_rows_engaged_v1() -> u64;
}

impl RocmDeviceMemory {
    /// Calls so far in the process that ran the large routed-expert kernels.
    #[must_use]
    pub fn large_experts_engaged(&self) -> u64 {
        // SAFETY: a process-wide counter read without arguments.
        unsafe { ffi::atlas_hip_qwen4_large_experts_engaged_v1() }
    }

    /// Those of them that ran the fast kernels.
    #[must_use]
    pub fn fast_experts_engaged(&self) -> u64 {
        // SAFETY: a process-wide counter read without arguments.
        unsafe { ffi::atlas_hip_qwen4_fast_experts_engaged_v1() }
    }

    /// Merged MoE steps launched in this process so far, for tests that must prove the path ran.
    #[doc(hidden)]
    #[must_use]
    pub fn routed_moe_rows_engaged(&self) -> u64 {
        // SAFETY: reads a host counter; no pointers cross the boundary.
        unsafe { atlas_hip_qwen4_moe_rows_engaged_v1() }
    }
}

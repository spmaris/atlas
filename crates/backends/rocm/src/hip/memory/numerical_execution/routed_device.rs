use super::packed_routed_experts::TABLE_ENTRY_BYTES;
use super::*;
use atlas_backend::PackedExpertTable;

/// `PackedRoutedExpertsBackend::execute_routed_experts_device`: `Ok(false)` when the native entry
/// reports before launching that the wide kernels do not apply.
#[allow(clippy::type_complexity, reason = "operand views grouped by role")]
pub(super) fn run(
    memory: &mut RocmDeviceMemory,
    (logits, table, top_k, input): (
        DeviceAllocationView<'_, RocmAllocation>,
        &PackedExpertTable<RocmAllocation>,
        usize,
        DeviceAllocationView<'_, RocmAllocation>,
    ),
    (hidden, intermediate, precision, selected): (u64, u64, atlas_core::ActivationPrecision, bool),
    (mut selection, mut activation, mut output): (
        DeviceAllocationViewMut<'_, RocmAllocation>,
        DeviceAllocationViewMut<'_, RocmAllocation>,
        DeviceAllocationViewMut<'_, RocmAllocation>,
    ),
) -> Result<bool, BackendError> {
    use atlas_backend::implementer::numerical::{check_mut, check_read};
    let geometry = |reason| BackendError::NumericalGeometry {
        primitive: Primitive::PackedRoutedExperts,
        reason,
    };
    let (Ok(k), Ok(candidates)) = (u32::try_from(top_k), u32::try_from(table.candidates)) else {
        return Err(geometry(NumericalGeometryFailure::SegmentCount));
    };
    if top_k == 0 || top_k > atlas_backend::MAX_PACKED_ROUTED_EXPERTS || table.candidates < top_k {
        return Err(geometry(NumericalGeometryFailure::SegmentCount));
    }
    if hidden == 0
        || intermediate == 0
        || !hidden.is_multiple_of(E2M1_BLOCK)
        || !intermediate.is_multiple_of(E2M1_BLOCK)
    {
        return Err(geometry(NumericalGeometryFailure::Block));
    }
    let overflow = || geometry(NumericalGeometryFailure::Overflow);
    let hidden_bytes = hidden.checked_mul(4).ok_or_else(overflow)?;
    let activation_bytes = intermediate
        .checked_mul(u64::from(k) * 4)
        .ok_or_else(overflow)?;
    let device = memory.device.id();
    let table_view = DeviceAllocationView::new(
        &table.allocation,
        0,
        u64::from(candidates) * TABLE_ENTRY_BYTES,
    )?;
    check_read(
        device,
        &logits,
        u64::from(candidates) * 4,
        4,
        NumericalOperand::Scores,
    )?;
    check_read(
        device,
        &table_view,
        table_view.length(),
        8,
        NumericalOperand::Weights,
    )?;
    check_read(device, &input, hidden_bytes, 4, NumericalOperand::Input)?;
    check_mut(
        device,
        &selection,
        u64::from(k) * 8,
        NumericalOperand::State,
    )?;
    check_mut(
        device,
        &activation,
        activation_bytes,
        NumericalOperand::State,
    )?;
    check_mut(device, &output, hidden_bytes, NumericalOperand::Output)?;
    let (scores, x, experts) = (source(&logits)?, source(&input)?, source(&table_view)?);
    let (selection_offset, activation_offset, output_offset) =
        (selection.offset(), activation.offset(), output.offset());
    let (picked, scratch, y) = (
        destination(&mut selection)?,
        destination(&mut activation)?,
        destination(&mut output)?,
    );
    bind_device(memory.ordinal)?;
    // SAFETY: the logits, expert table, input, selection scratch, activation scratch and output
    // are validated on the bound device at their exact lengths; selection, activation and output
    // are distinct exclusive borrows and every owner survives the launches.
    let value = unsafe {
        ffi::atlas_hip_packed_routed_experts_device_v1(
            x,
            input.offset(),
            scores,
            logits.offset(),
            candidates,
            k,
            experts,
            0,
            table.flags,
            hidden,
            intermediate,
            u32::from(atlas_backend::implementer::numerical::rounds_to_bf16(
                precision,
            )),
            scratch,
            activation_offset,
            picked,
            selection_offset,
            y,
            output_offset,
            u32::from(selected),
        )
    };
    // The native entry returns -1 before launching anything when the wide kernels do not apply.
    if value == -1 {
        return Ok(false);
    }
    status(Primitive::PackedRoutedExperts, Stage::Execute, value).map(|()| true)
}

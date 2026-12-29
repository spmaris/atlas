use super::*;
use atlas_backend::implementer::qwen4::{
    validate_indexer_append, validate_indexer_score, validate_indexer_select,
    validate_indexer_select_sequence,
};

fn dtype_code(g: &Qwen4IndexerGeometry) -> u32 {
    if g.weight_dtype() == StoredDType::F32 {
        1
    } else {
        2
    }
}

pub(super) fn append(
    memory: &mut RocmDeviceMemory,
    key: DeviceAllocationView<'_, RocmAllocation>,
    norm: DeviceAllocationView<'_, RocmAllocation>,
    g: Qwen4IndexerGeometry,
    position: u64,
    mut state: Qwen4IndexerKeys<'_, RocmAllocation>,
) -> Result<(), BackendError> {
    match validate_indexer_append(memory.device.id(), &key, &norm, &g, position, &state) {
        Ok(()) => {}
        Err(e) => return Err(e),
    }
    let inputs = match (rows_source(&key), source(&norm)) {
        (Ok(a), Ok(b)) => (a, b),
        (Err(e), _) | (_, Err(e)) => return Err(e),
    };
    let (tail_offset, pooled_offset) = (state.tail.offset(), state.pooled.offset());
    let targets = match (destination(&mut state.tail), destination(&mut state.pooled)) {
        (Ok(a), Ok(b)) => (a, b),
        (Err(e), _) | (_, Err(e)) => return Err(e),
    };
    match bind_device(memory.ordinal) {
        Ok(()) => {}
        Err(e) => return Err(e),
    }
    // SAFETY: validation proves the spans of allocations of the bound device, the key possibly
    // in pinned host rows that it addresses; tail, pooled are exclusive.
    let value = unsafe {
        ffi::atlas_hip_qwen4_indexer_append_v1(
            inputs.0,
            key.offset(),
            inputs.1,
            norm.offset(),
            g.head_dim(),
            g.ratio(),
            g.rotary_dim(),
            g.epsilon(),
            g.rope_base(),
            g.groups(),
            position,
            dtype_code(&g),
            u32::from(numerical::rounds_to_bf16(g.precision())),
            targets.0,
            tail_offset,
            targets.1,
            pooled_offset,
        )
    };
    status(Primitive::GroupedAttention, Stage::Execute, value)
}

pub(super) fn score(
    memory: &mut RocmDeviceMemory,
    query: DeviceAllocationView<'_, RocmAllocation>,
    norm: DeviceAllocationView<'_, RocmAllocation>,
    g: Qwen4IndexerGeometry,
    position: u64,
    pooled: DeviceAllocationView<'_, RocmAllocation>,
    mut scores: DeviceAllocationViewMut<'_, RocmAllocation>,
) -> Result<(), BackendError> {
    match validate_indexer_score(
        memory.device.id(),
        &query,
        &norm,
        &g,
        position,
        &pooled,
        &scores,
    ) {
        Ok(()) => {}
        Err(e) => return Err(e),
    }
    let inputs = match (source(&query), source(&norm), source(&pooled)) {
        (Ok(a), Ok(b), Ok(c)) => (a, b, c),
        (Err(e), ..) | (_, Err(e), _) | (_, _, Err(e)) => return Err(e),
    };
    let scores_offset = scores.offset();
    let target = match destination(&mut scores) {
        Ok(v) => v,
        Err(e) => return Err(e),
    };
    match bind_device(memory.ordinal) {
        Ok(()) => {}
        Err(e) => return Err(e),
    }
    // SAFETY: validation proves the spans on the bound device; scores is an exclusive borrow.
    let value = unsafe {
        ffi::atlas_hip_qwen4_indexer_score_v1(
            inputs.0,
            query.offset(),
            inputs.1,
            norm.offset(),
            g.heads(),
            g.head_dim(),
            g.ratio(),
            g.rotary_dim(),
            g.epsilon(),
            g.rope_base(),
            g.groups(),
            position,
            dtype_code(&g),
            u32::from(numerical::rounds_to_bf16(g.precision())),
            inputs.2,
            pooled.offset(),
            target,
            scores_offset,
        )
    };
    status(Primitive::GroupedAttention, Stage::Execute, value)
}

pub(super) fn select(
    memory: &mut RocmDeviceMemory,
    scores: DeviceAllocationView<'_, RocmAllocation>,
    count: u64,
    mut groups: DeviceAllocationViewMut<'_, RocmAllocation>,
) -> Result<(), BackendError> {
    match validate_indexer_select(memory.device.id(), &scores, count, &groups) {
        Ok(()) => {}
        Err(e) => return Err(e),
    }
    let input = match source(&scores) {
        Ok(v) => v,
        Err(e) => return Err(e),
    };
    let groups_offset = groups.offset();
    let target = match destination(&mut groups) {
        Ok(v) => v,
        Err(e) => return Err(e),
    };
    match bind_device(memory.ordinal) {
        Ok(()) => {}
        Err(e) => return Err(e),
    }
    // SAFETY: validation proves the spans on the bound device; groups is an exclusive borrow.
    let value = unsafe {
        ffi::atlas_hip_qwen4_indexer_select_v1(
            input,
            scores.offset(),
            scores.length() / 4,
            count,
            target,
            groups_offset,
        )
    };
    status(Primitive::GroupedAttention, Stage::Execute, value)
}

pub(super) fn select_sequence(
    memory: &mut RocmDeviceMemory,
    g: &Qwen4IndexerGeometry,
    first: u64,
    rows: u64,
    scores: &DeviceAllocationView<'_, RocmAllocation>,
    count: u64,
    mut groups: DeviceAllocationViewMut<'_, RocmAllocation>,
) -> Result<(), BackendError> {
    let device = memory.device.id();
    match validate_indexer_select_sequence(device, g, first, rows, scores, count, &groups) {
        Ok(()) => {}
        Err(e) => return Err(e),
    }
    let used = match u32::try_from(rows) {
        Ok(v) => v,
        Err(_) => {
            return Err(BackendError::NumericalGeometry {
                primitive: NumericalPrimitive::GroupedAttention,
                reason: NumericalGeometryFailure::SegmentCount,
            });
        }
    };
    let input = match source(scores) {
        Ok(v) => v,
        Err(e) => return Err(e),
    };
    let groups_offset = groups.offset();
    let target = match destination(&mut groups) {
        Ok(v) => v,
        Err(e) => return Err(e),
    };
    match bind_device(memory.ordinal) {
        Ok(()) => {}
        Err(e) => return Err(e),
    }
    // SAFETY: validation proves both spans on the bound device and that no row has more
    // complete groups than the row of scores it reads; groups is an exclusive borrow.
    let value = unsafe {
        ffi::atlas_hip_qwen4_indexer_select_sequence_v1(
            input,
            scores.offset(),
            g.groups(),
            g.ratio(),
            first,
            used,
            count,
            target,
            groups_offset,
        )
    };
    status(Primitive::GroupedAttention, Stage::Execute, value)
}

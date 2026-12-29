use super::*;

pub(super) fn visible_positions(
    s: &GroupedAttentionSelection<'_, ReferenceAllocation>,
    position: u64,
) -> Result<Vec<usize>, BackendError> {
    let bytes = match source(&s.groups) {
        Ok(v) => v,
        Err(e) => return Err(e),
    };
    let sizes = (
        usize_of(s.ratio),
        usize_of(s.tail_start),
        usize_of(position),
    );
    let (ratio, tail_start, position) = match sizes {
        (Ok(a), Ok(b), Ok(c)) => (a, b, c),
        (Err(e), ..) | (_, Err(e), _) | (_, _, Err(e)) => return Err(e),
    };
    let mut visible = Vec::new();
    let mut previous: Option<usize> = None;
    for chunk in bytes.as_chunks::<4>().0 {
        let group = u32::from_le_bytes(*chunk) as usize;
        let ascending = previous.is_none_or(|p| p < group);
        if !ascending || (group + 1) * ratio > tail_start {
            return Err(BackendError::NumericalGeometry {
                primitive: Primitive::GroupedAttention,
                reason: atlas_backend::NumericalGeometryFailure::KeyCount,
            });
        }
        previous = Some(group);
        visible.extend(group * ratio..(group + 1) * ratio);
    }
    visible.extend(tail_start..=position);
    Ok(visible)
}

fn dims(g: &Qwen4IndexerGeometry) -> Result<IndexerDims, BackendError> {
    let sizes = (
        usize_of(g.heads()),
        usize_of(g.head_dim()),
        usize_of(g.ratio()),
        usize_of(g.rotary_dim()),
    );
    match sizes {
        (Ok(heads), Ok(head_dim), Ok(ratio), Ok(rotary_dim)) => Ok(IndexerDims {
            heads,
            head_dim,
            ratio,
            rotary_dim,
            epsilon: g.epsilon(),
            rope_base: g.rope_base(),
        }),
        (Err(e), ..) | (_, Err(e), ..) | (_, _, Err(e), _) | (_, _, _, Err(e)) => Err(e),
    }
}

pub(super) fn append(
    m: &mut ReferenceDeviceMemory,
    key: DeviceAllocationView<'_, ReferenceAllocation>,
    norm: DeviceAllocationView<'_, ReferenceAllocation>,
    g: Qwen4IndexerGeometry,
    position: u64,
    mut state: Qwen4IndexerKeys<'_, ReferenceAllocation>,
) -> Result<(), BackendError> {
    match qwen4::validate_indexer_append(m.device.id(), &key, &norm, &g, position, &state) {
        Ok(()) => {}
        Err(e) => return Err(e),
    }
    let d = match dims(&g) {
        Ok(v) => v,
        Err(e) => return Err(e),
    };
    // The key may be pinned host rows.
    let inputs = (
        rows_source(&key).map(f32_vec),
        read_f32_weights(&norm, g.weight_dtype()),
    );
    let (key, norm) = match inputs {
        (Ok(a), Ok(b)) => (a, b),
        (Err(e), _) | (_, Err(e)) => return Err(e),
    };
    let cached = (
        read_mut_f32(&mut state.tail),
        read_mut_stored(&mut state.pooled, g.precision()),
    );
    let (mut tail, mut pooled) = match cached {
        (Ok(a), Ok(b)) => (a, b),
        (Err(e), _) | (_, Err(e)) => return Err(e),
    };
    let at = match usize_of(position) {
        Ok(v) => v,
        Err(e) => return Err(e),
    };
    let serial = state.tail.allocation_mut().serial;
    let (offset, bytes) = (state.tail.offset(), state.tail.length());
    let primitive = Primitive::GroupedAttention;
    match m.numerical_begin(primitive, Stage::Execute, Some(serial), offset, bytes) {
        Ok(()) => {}
        Err(e) => return Err(e),
    }
    let r = rounding(g.precision());
    indexer_append(d, &key, &norm, at, &mut tail, &mut pooled, r);
    // The pooled keys are narrowed before the tail is written: a refused value
    // leaves both as they were.
    let pooled = match stored_bytes_of(&pooled, g.precision()) {
        Ok(v) => v,
        Err(e) => return Err(e),
    };
    match write_f32(&mut state.tail, &tail) {
        Ok(()) => {}
        Err(e) => return Err(e),
    }
    match write_bytes(&mut state.pooled, &pooled) {
        Ok(()) => {}
        Err(e) => return Err(e),
    }
    m.numerical_finish(primitive, Stage::Execute, Some(serial), offset, bytes)
}

pub(super) fn score(
    m: &mut ReferenceDeviceMemory,
    query: DeviceAllocationView<'_, ReferenceAllocation>,
    norm: DeviceAllocationView<'_, ReferenceAllocation>,
    g: Qwen4IndexerGeometry,
    position: u64,
    pooled: DeviceAllocationView<'_, ReferenceAllocation>,
    mut scores: DeviceAllocationViewMut<'_, ReferenceAllocation>,
) -> Result<(), BackendError> {
    let device = m.device.id();
    match qwen4::validate_indexer_score(device, &query, &norm, &g, position, &pooled, &scores) {
        Ok(()) => {}
        Err(e) => return Err(e),
    }
    let d = match dims(&g) {
        Ok(v) => v,
        Err(e) => return Err(e),
    };
    let inputs = (
        read_f32(&query),
        read_f32_weights(&norm, g.weight_dtype()),
        read_stored(&pooled, g.precision()),
        usize_of(position),
        usize_of(g.complete_groups(position)),
    );
    let (query, norm, pooled, at, groups) = match inputs {
        (Ok(a), Ok(b), Ok(c), Ok(p), Ok(n)) => (a, b, c, p, n),
        (Err(e), ..) | (_, Err(e), ..) | (_, _, Err(e), ..) => return Err(e),
        (_, _, _, Err(e), _) | (_, _, _, _, Err(e)) => return Err(e),
    };
    let mut out = match read_mut_f32(&mut scores) {
        Ok(v) => v,
        Err(e) => return Err(e),
    };
    let serial = scores.allocation_mut().serial;
    let (offset, bytes) = (scores.offset(), scores.length());
    let primitive = Primitive::GroupedAttention;
    match m.numerical_begin(primitive, Stage::Execute, Some(serial), offset, bytes) {
        Ok(()) => {}
        Err(e) => return Err(e),
    }
    let r = rounding(g.precision());
    let values = indexer_scores(d, &query, &norm, at, &pooled, groups, r);
    out[..groups].copy_from_slice(&values);
    match write_f32(&mut scores, &out) {
        Ok(()) => {}
        Err(e) => return Err(e),
    }
    m.numerical_finish(primitive, Stage::Execute, Some(serial), offset, bytes)
}

/// The oracle's rule: by score, ties (-0.0 and 0.0 among them) to the lower index.
pub(super) fn select(
    m: &mut ReferenceDeviceMemory,
    scores: DeviceAllocationView<'_, ReferenceAllocation>,
    count: u64,
    mut groups: DeviceAllocationViewMut<'_, ReferenceAllocation>,
) -> Result<(), BackendError> {
    match qwen4::validate_indexer_select(m.device.id(), &scores, count, &groups) {
        Ok(()) => {}
        Err(e) => return Err(e),
    }
    let (scores, count) = match (read_f32(&scores), usize_of(count)) {
        (Ok(a), Ok(b)) => (a, b),
        (Err(e), _) | (_, Err(e)) => return Err(e),
    };
    if scores.iter().any(|s| s.is_nan()) {
        return Err(BackendError::NanGroupScore);
    }
    let serial = groups.allocation_mut().serial;
    let (offset, bytes) = (groups.offset(), groups.length());
    let primitive = Primitive::GroupedAttention;
    match m.numerical_begin(primitive, Stage::Execute, Some(serial), offset, bytes) {
        Ok(()) => {}
        Err(e) => return Err(e),
    }
    let mut chosen: Vec<u32> = (0..scores.len()).map(|i| i as u32).collect();
    chosen.sort_by(|a, b| {
        let by_score = scores[*b as usize].partial_cmp(&scores[*a as usize]);
        by_score.unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(b))
    });
    chosen.truncate(count);
    chosen.sort_unstable();
    let target = match destination(&mut groups) {
        Ok(v) => v,
        Err(e) => return Err(e),
    };
    for (slot, group) in target.as_chunks_mut::<4>().0.iter_mut().zip(chosen) {
        *slot = group.to_le_bytes();
    }
    m.numerical_finish(primitive, Stage::Execute, Some(serial), offset, bytes)
}

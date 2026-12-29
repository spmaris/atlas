//! Shapes and operand checks of the Qwen4 attention indexer and selected-group attention.

use crate::numerical::{
    check_mut, check_reads, checked_eps, float_weight_bytes, invalid, span_bytes,
};
use crate::{
    BackendError, DeviceAllocation, DeviceAllocationView, DeviceAllocationViewMut, DeviceId,
    GroupedAttentionCache, GroupedAttentionExecutionBackend, GroupedAttentionGeometry,
    GroupedAttentionInputs, GroupedAttentionNorms, GroupedAttentionSequenceRow,
    NumericalGeometryFailure, NumericalOperand, NumericalPrimitive,
    grouped_attention::{sequence_position, validate_grouped_attention},
};
use atlas_core::{ActivationPrecision, StoredDType};

const PRIMITIVE: NumericalPrimitive = NumericalPrimitive::GroupedAttention;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Qwen4IndexerGeometry {
    heads: u64,
    head_dim: u64,
    ratio: u64,
    rotary_dim: u64,
    epsilon: f32,
    rope_base: f32,
    groups: u64,
    precision: ActivationPrecision,
    weight_dtype: StoredDType,
}

impl Qwen4IndexerGeometry {
    #[allow(
        clippy::too_many_arguments,
        reason = "the geometry is the explicit, validated shape of one operation"
    )]
    pub fn new(
        heads: u64,
        head_dim: u64,
        ratio: u64,
        rotary_dim: u64,
        epsilon: f32,
        rope_base: f32,
        groups: u64,
        precision: ActivationPrecision,
        weight_dtype: StoredDType,
    ) -> Result<Self, BackendError> {
        match checked_eps(epsilon, PRIMITIVE) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        match float_weight_bytes(weight_dtype) {
            Ok(_) => {}
            Err(e) => return Err(e),
        }
        if rotary_dim == 0 || !rotary_dim.is_multiple_of(2) || rotary_dim > head_dim {
            return Err(invalid(
                PRIMITIVE,
                NumericalGeometryFailure::RotaryDimensions,
            ));
        }
        if !rope_base.is_finite() || rope_base <= 1. {
            return Err(invalid(PRIMITIVE, NumericalGeometryFailure::RotaryBase));
        }
        let geometry = Self {
            heads,
            head_dim,
            ratio,
            rotary_dim,
            epsilon,
            rope_base,
            groups,
            precision,
            weight_dtype,
        };
        let sizes = (
            geometry.tail_bytes(),
            geometry.pooled_bytes(),
            span_bytes(&[heads, head_dim], 4, PRIMITIVE),
        );
        match sizes {
            (Ok(_), Ok(_), Ok(_)) => Ok(geometry),
            (Err(e), ..) | (_, Err(e), _) | (_, _, Err(e)) => Err(e),
        }
    }

    #[must_use]
    pub const fn heads(&self) -> u64 {
        self.heads
    }
    #[must_use]
    pub const fn head_dim(&self) -> u64 {
        self.head_dim
    }
    #[must_use]
    pub const fn ratio(&self) -> u64 {
        self.ratio
    }
    #[must_use]
    pub const fn rotary_dim(&self) -> u64 {
        self.rotary_dim
    }
    #[must_use]
    pub const fn epsilon(&self) -> f32 {
        self.epsilon
    }
    #[must_use]
    pub const fn rope_base(&self) -> f32 {
        self.rope_base
    }
    #[must_use]
    pub const fn groups(&self) -> u64 {
        self.groups
    }
    #[must_use]
    pub const fn precision(&self) -> ActivationPrecision {
        self.precision
    }
    #[must_use]
    pub const fn weight_dtype(&self) -> StoredDType {
        self.weight_dtype
    }
    #[must_use]
    pub const fn complete_groups(&self, position: u64) -> u64 {
        (position + 1) / self.ratio
    }
    pub fn tail_bytes(&self) -> Result<u64, BackendError> {
        span_bytes(&[self.ratio, self.head_dim], 4, PRIMITIVE)
    }
    /// Bytes of the pooled keys `[groups][head_dim]`, each element
    /// `ActivationPrecision::stored_bytes` long.
    pub fn pooled_bytes(&self) -> Result<u64, BackendError> {
        let element = self.precision.stored_bytes();
        span_bytes(&[self.groups, self.head_dim], element, PRIMITIVE)
    }
    pub fn scores_bytes(&self) -> Result<u64, BackendError> {
        span_bytes(&[self.groups], 4, PRIMITIVE)
    }
}

pub struct Qwen4IndexerKeys<'a, A: DeviceAllocation> {
    pub tail: DeviceAllocationViewMut<'a, A>,
    pub pooled: DeviceAllocationViewMut<'a, A>,
}

impl<A: DeviceAllocation> Qwen4IndexerKeys<'_, A> {
    /// The same spans, borrowed for a shorter lifetime.
    pub const fn reborrow(&mut self) -> Qwen4IndexerKeys<'_, A> {
        Qwen4IndexerKeys {
            tail: self.tail.reborrow(),
            pooled: self.pooled.reborrow(),
        }
    }
}

/// One sequence's key of a multi-sequence indexer append: its own state and position.
pub struct Qwen4IndexerAppendRow<'a, A: DeviceAllocation> {
    pub key: DeviceAllocationView<'a, A>,
    pub position: u64,
    pub state: Qwen4IndexerKeys<'a, A>,
}

/// Attended keys: `count` ascending groups of `ratio` positions, then `tail_start..=position`.
pub struct GroupedAttentionSelection<'a, A: DeviceAllocation> {
    pub groups: DeviceAllocationView<'a, A>,
    pub count: u64,
    pub ratio: u64,
    pub tail_start: u64,
}

fn group_bound(g: &Qwen4IndexerGeometry, position: u64) -> Result<(), BackendError> {
    if g.ratio == 0 || g.heads == 0 || position / g.ratio >= g.groups {
        return Err(invalid(PRIMITIVE, NumericalGeometryFailure::Position));
    }
    Ok(())
}

pub fn validate_indexer_append<A: DeviceAllocation>(
    device: DeviceId,
    key: &DeviceAllocationView<'_, A>,
    norm: &DeviceAllocationView<'_, A>,
    g: &Qwen4IndexerGeometry,
    position: u64,
    state: &Qwen4IndexerKeys<'_, A>,
) -> Result<(), BackendError> {
    match group_bound(g, position) {
        Ok(()) => {}
        Err(e) => return Err(e),
    }
    let element = match float_weight_bytes(g.weight_dtype) {
        Ok(v) => v,
        Err(e) => return Err(e),
    };
    let sizes = (g.tail_bytes(), g.pooled_bytes());
    let (tail, pooled) = match sizes {
        (Ok(a), Ok(b)) => (a, b),
        (Err(e), _) | (_, Err(e)) => return Err(e),
    };
    let row = g.head_dim * 4;
    match check_reads(
        device,
        &[
            (key, row, 4, NumericalOperand::Key),
            (
                norm,
                g.head_dim * element,
                element,
                NumericalOperand::NormWeight,
            ),
        ],
    ) {
        Ok(()) => {}
        Err(e) => return Err(e),
    }
    match check_mut(device, &state.tail, tail, NumericalOperand::Cache) {
        Ok(()) => {}
        Err(e) => return Err(e),
    }
    check_mut(device, &state.pooled, pooled, NumericalOperand::Cache)
}

pub fn validate_indexer_score<A: DeviceAllocation>(
    device: DeviceId,
    query: &DeviceAllocationView<'_, A>,
    norm: &DeviceAllocationView<'_, A>,
    g: &Qwen4IndexerGeometry,
    position: u64,
    pooled: &DeviceAllocationView<'_, A>,
    scores: &DeviceAllocationViewMut<'_, A>,
) -> Result<(), BackendError> {
    match group_bound(g, position) {
        Ok(()) => {}
        Err(e) => return Err(e),
    }
    if g.complete_groups(position) == 0 {
        return Err(invalid(PRIMITIVE, NumericalGeometryFailure::KeyCount));
    }
    let element = match float_weight_bytes(g.weight_dtype) {
        Ok(v) => v,
        Err(e) => return Err(e),
    };
    let sizes = (g.pooled_bytes(), g.scores_bytes());
    let (pooled_bytes, scores_bytes) = match sizes {
        (Ok(a), Ok(b)) => (a, b),
        (Err(e), _) | (_, Err(e)) => return Err(e),
    };
    match check_reads(
        device,
        &[
            (query, g.heads * g.head_dim * 4, 4, NumericalOperand::Query),
            (
                norm,
                g.head_dim * element,
                element,
                NumericalOperand::NormWeight,
            ),
            (
                pooled,
                pooled_bytes,
                g.precision.stored_bytes(),
                NumericalOperand::Cache,
            ),
        ],
    ) {
        Ok(()) => {}
        Err(e) => return Err(e),
    }
    check_mut(device, scores, scores_bytes, NumericalOperand::Scores)
}

/// `scores` holds one F32 per group; `groups` exactly `count` of them, at most all.
pub fn validate_indexer_select<A: DeviceAllocation>(
    device: DeviceId,
    scores: &DeviceAllocationView<'_, A>,
    count: u64,
    groups: &DeviceAllocationViewMut<'_, A>,
) -> Result<(), BackendError> {
    let total = scores.length() / 4;
    if count == 0 || count > total {
        return Err(invalid(PRIMITIVE, NumericalGeometryFailure::KeyCount));
    }
    if total >= 1 << 24 {
        return Err(invalid(PRIMITIVE, NumericalGeometryFailure::RowLimit));
    }
    match check_reads(device, &[(scores, total * 4, 4, NumericalOperand::Scores)]) {
        Ok(()) => {}
        Err(e) => return Err(e),
    }
    check_mut(device, groups, count * 4, NumericalOperand::Output)
}

/// `scores` holds `rows` rows of `g.groups()` scores and `groups` as many of `count`; every
/// row has a complete group and none more than `g.groups()`.
pub fn validate_indexer_select_sequence<A: DeviceAllocation>(
    device: DeviceId,
    g: &Qwen4IndexerGeometry,
    first: u64,
    rows: u64,
    scores: &DeviceAllocationView<'_, A>,
    count: u64,
    groups: &DeviceAllocationViewMut<'_, A>,
) -> Result<(), BackendError> {
    let Some(last) = rows.checked_sub(1).and_then(|r| first.checked_add(r)) else {
        return Err(invalid(PRIMITIVE, NumericalGeometryFailure::SegmentCount));
    };
    match group_bound(g, last) {
        Ok(()) => {}
        Err(e) => return Err(e),
    }
    if count == 0 || count > g.groups || g.complete_groups(first) == 0 {
        return Err(invalid(PRIMITIVE, NumericalGeometryFailure::KeyCount));
    }
    if g.groups >= 1 << 24 {
        return Err(invalid(PRIMITIVE, NumericalGeometryFailure::RowLimit));
    }
    let sizes = (
        span_bytes(&[rows, g.groups], 4, PRIMITIVE),
        span_bytes(&[rows, count], 4, PRIMITIVE),
    );
    let (scores_bytes, groups_bytes) = match sizes {
        (Ok(a), Ok(b)) => (a, b),
        (Err(e), _) | (_, Err(e)) => return Err(e),
    };
    match check_reads(
        device,
        &[(scores, scores_bytes, 4, NumericalOperand::Scores)],
    ) {
        Ok(()) => {}
        Err(e) => return Err(e),
    }
    check_mut(device, groups, groups_bytes, NumericalOperand::Output)
}

/// The part of `scores` that row `r` of a same-sequence score call writes, after
/// checking that `scores` holds exactly `rows` rows of `g.groups()` scores.
pub fn sequence_scores_row<'a, A: DeviceAllocation>(
    scores: &'a mut DeviceAllocationViewMut<'_, A>,
    r: usize,
    rows: usize,
    g: &Qwen4IndexerGeometry,
) -> Result<DeviceAllocationViewMut<'a, A>, BackendError> {
    let row = match g.scores_bytes() {
        Ok(v) => v,
        Err(e) => return Err(e),
    };
    if rows == 0 || r >= rows {
        return Err(invalid(PRIMITIVE, NumericalGeometryFailure::SegmentCount));
    }
    let expected = match span_bytes(&[rows as u64, g.groups], 4, PRIMITIVE) {
        Ok(v) => v,
        Err(e) => return Err(e),
    };
    if scores.length() != expected {
        return Err(BackendError::NumericalSpan {
            operand: NumericalOperand::Scores,
            expected,
            actual: scores.length(),
        });
    }
    let offset = scores.offset() + r as u64 * row;
    DeviceAllocationViewMut::new(scores.allocation_mut(), offset, row)
}

pub(crate) fn score_sequence<B: GroupedAttentionExecutionBackend + ?Sized>(
    backend: &mut B,
    queries: &[DeviceAllocationView<'_, B::Allocation>],
    norm: &DeviceAllocationView<'_, B::Allocation>,
    g: Qwen4IndexerGeometry,
    first: u64,
    pooled: &DeviceAllocationView<'_, B::Allocation>,
    mut scores: DeviceAllocationViewMut<'_, B::Allocation>,
) -> Result<(), BackendError> {
    if queries.is_empty() {
        return Err(invalid(PRIMITIVE, NumericalGeometryFailure::SegmentCount));
    }
    for (r, query) in queries.iter().enumerate() {
        let position = match sequence_position(first, r) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let row = match sequence_scores_row(&mut scores, r, queries.len(), &g) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        match backend.execute_qwen4_indexer_score(
            query.reborrow(),
            norm.reborrow(),
            g,
            position,
            pooled.reborrow(),
            row,
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

pub(crate) fn select_sequence<B: GroupedAttentionExecutionBackend + ?Sized>(
    backend: &mut B,
    g: &Qwen4IndexerGeometry,
    first: u64,
    rows: u64,
    count: u64,
    (scores, mut groups): (
        DeviceAllocationView<'_, B::Allocation>,
        DeviceAllocationViewMut<'_, B::Allocation>,
    ),
) -> Result<(), BackendError> {
    let device = backend.device().id();
    match validate_indexer_select_sequence(device, g, first, rows, &scores, count, &groups) {
        Ok(()) => {}
        Err(e) => return Err(e),
    }
    let base = groups.offset();
    for r in 0..rows {
        let complete = g.complete_groups(first + r);
        let taken = complete.min(count);
        let offset = scores.offset() + r * g.groups * 4;
        let row = match DeviceAllocationView::new(scores.allocation(), offset, complete * 4) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let offset = base + r * count * 4;
        let list = match DeviceAllocationViewMut::new(groups.allocation_mut(), offset, taken * 4) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        match backend.execute_qwen4_indexer_select(row, taken, list) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

pub(crate) fn attend_selected_sequence<B: GroupedAttentionExecutionBackend + ?Sized>(
    backend: &mut B,
    norms: &GroupedAttentionNorms<'_, B::Allocation>,
    g: GroupedAttentionGeometry,
    first: u64,
    rows: &mut [GroupedAttentionSequenceRow<'_, B::Allocation>],
    selections: &[GroupedAttentionSelection<'_, B::Allocation>],
    mut cache: GroupedAttentionCache<'_, B::Allocation>,
) -> Result<(), BackendError> {
    if rows.is_empty() || rows.len() != selections.len() {
        return Err(invalid(PRIMITIVE, NumericalGeometryFailure::SegmentCount));
    }
    for (r, (row, s)) in rows.iter_mut().zip(selections).enumerate() {
        let position = match sequence_position(first, r) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let inputs = GroupedAttentionInputs {
            gated_query: row.inputs.gated_query.reborrow(),
            key: row.inputs.key.reborrow(),
            value: row.inputs.value.reborrow(),
        };
        let selection = GroupedAttentionSelection {
            groups: s.groups.reborrow(),
            count: s.count,
            ratio: s.ratio,
            tail_start: s.tail_start,
        };
        let cache = GroupedAttentionCache {
            keys: cache.keys.reborrow(),
            values: cache.values.reborrow(),
        };
        match backend.execute_grouped_attention_selected(
            inputs,
            norms.reborrow(),
            g,
            position,
            selection,
            cache,
            row.output.reborrow(),
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

#[allow(
    clippy::too_many_arguments,
    reason = "one argument per operand of the operation"
)]
pub fn validate_grouped_attention_selected<A: DeviceAllocation>(
    device: DeviceId,
    inputs: &GroupedAttentionInputs<'_, A>,
    norms: &GroupedAttentionNorms<'_, A>,
    g: &GroupedAttentionGeometry,
    position: u64,
    selection: &GroupedAttentionSelection<'_, A>,
    cache: &GroupedAttentionCache<'_, A>,
    output: &DeviceAllocationViewMut<'_, A>,
) -> Result<(), BackendError> {
    let s = selection;
    let selected = s.count.checked_mul(s.ratio);
    let fits = match selected {
        Some(keys) => {
            s.ratio != 0
                && s.count != 0
                && s.tail_start.is_multiple_of(s.ratio)
                && keys <= s.tail_start
                && s.tail_start <= position + 1
        }
        None => false,
    };
    if !fits {
        return Err(invalid(PRIMITIVE, NumericalGeometryFailure::KeyCount));
    }
    match check_reads(
        device,
        &[(&s.groups, s.count * 4, 4, NumericalOperand::Input)],
    ) {
        Ok(()) => {}
        Err(e) => return Err(e),
    }
    validate_grouped_attention(device, inputs, norms, g, position, cache, output)
}

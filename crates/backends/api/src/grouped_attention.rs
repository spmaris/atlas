use crate::numerical::{
    check_mut, check_reads, checked_eps, float_weight_bytes, invalid, span_bytes,
};
use crate::{
    BackendError, DeviceAllocation, DeviceAllocationView, DeviceAllocationViewMut, DeviceId,
    DeviceMemoryBackend, NumericalGeometryFailure, NumericalOperand, NumericalPrimitive,
};
use atlas_core::{ActivationPrecision, StoredDType};

const PRIMITIVE: NumericalPrimitive = NumericalPrimitive::GroupedAttention;

/// Geometry of gated grouped-query attention for one token.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GroupedAttentionGeometry {
    heads: u64,
    kv_heads: u64,
    head_dim: u64,
    rotary_dim: u64,
    epsilon: f32,
    rope_base: f32,
    max_context: u64,
    precision: ActivationPrecision,
    weight_dtype: StoredDType,
}

impl GroupedAttentionGeometry {
    #[allow(
        clippy::too_many_arguments,
        reason = "the geometry is the explicit, validated shape of one operation"
    )]
    pub fn new(
        heads: u64,
        kv_heads: u64,
        head_dim: u64,
        rotary_dim: u64,
        epsilon: f32,
        rope_base: f32,
        max_context: u64,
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
        if kv_heads == 0 || !heads.is_multiple_of(kv_heads) {
            return Err(invalid(PRIMITIVE, NumericalGeometryFailure::ZeroDimension));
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
            kv_heads,
            head_dim,
            rotary_dim,
            epsilon,
            rope_base,
            max_context,
            precision,
            weight_dtype,
        };
        match geometry.cache_bytes() {
            Ok(_) => Ok(geometry),
            Err(e) => Err(e),
        }
    }

    #[must_use]
    pub const fn heads(&self) -> u64 {
        self.heads
    }
    #[must_use]
    pub const fn kv_heads(&self) -> u64 {
        self.kv_heads
    }
    #[must_use]
    pub const fn head_dim(&self) -> u64 {
        self.head_dim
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
    pub const fn max_context(&self) -> u64 {
        self.max_context
    }
    #[must_use]
    pub const fn precision(&self) -> ActivationPrecision {
        self.precision
    }
    #[must_use]
    pub const fn weight_dtype(&self) -> StoredDType {
        self.weight_dtype
    }
    /// Bytes of one of the two caches, `[max_context][kv_heads][head_dim]`, each
    /// element `ActivationPrecision::stored_bytes` long.
    pub fn cache_bytes(&self) -> Result<u64, BackendError> {
        span_bytes(
            &[self.max_context, self.kv_heads, self.head_dim],
            self.precision.stored_bytes(),
            PRIMITIVE,
        )
    }
}

/// Activations of the three input projections for the token.
pub struct GroupedAttentionInputs<'a, A: DeviceAllocation> {
    /// `[heads][2 * head_dim]`, per head `[query | gate]`.
    pub gated_query: DeviceAllocationView<'a, A>,
    /// `[kv_heads * head_dim]`.
    pub key: DeviceAllocationView<'a, A>,
    /// `[kv_heads * head_dim]`.
    pub value: DeviceAllocationView<'a, A>,
}

/// Per-head `(1 + w)` norms of query and key, `[head_dim]` each.
pub struct GroupedAttentionNorms<'a, A: DeviceAllocation> {
    pub query: DeviceAllocationView<'a, A>,
    pub key: DeviceAllocationView<'a, A>,
}

/// Key and value caches of one layer and sequence, each
/// `[max_context][kv_heads][head_dim]` holding already-rounded values: BF16 under
/// `ActivationPrecision::Bf16`, F32 under `F32`.
pub struct GroupedAttentionCache<'a, A: DeviceAllocation> {
    pub keys: DeviceAllocationViewMut<'a, A>,
    pub values: DeviceAllocationViewMut<'a, A>,
}

/// One sequence's token of a multi-sequence attention call: its own inputs,
/// position, caches and output.
pub struct GroupedAttentionRow<'a, A: DeviceAllocation> {
    pub inputs: GroupedAttentionInputs<'a, A>,
    pub position: u64,
    pub cache: GroupedAttentionCache<'a, A>,
    pub output: DeviceAllocationViewMut<'a, A>,
}

/// One token of a same-sequence attention call: its own inputs and output;
/// the position and cache come from the call.
pub struct GroupedAttentionSequenceRow<'a, A: DeviceAllocation> {
    pub inputs: GroupedAttentionInputs<'a, A>,
    pub output: DeviceAllocationViewMut<'a, A>,
}

impl<A: DeviceAllocation> GroupedAttentionRow<'_, A> {
    /// Views of the inputs, then mutable views of the caches and output, for one call.
    fn parts(
        &mut self,
    ) -> (
        GroupedAttentionInputs<'_, A>,
        GroupedAttentionCache<'_, A>,
        DeviceAllocationViewMut<'_, A>,
    ) {
        (
            GroupedAttentionInputs {
                gated_query: self.inputs.gated_query.reborrow(),
                key: self.inputs.key.reborrow(),
                value: self.inputs.value.reborrow(),
            },
            GroupedAttentionCache {
                keys: self.cache.keys.reborrow(),
                values: self.cache.values.reborrow(),
            },
            self.output.reborrow(),
        )
    }
}

impl<A: DeviceAllocation> GroupedAttentionNorms<'_, A> {
    /// A second set of views of the same spans.
    #[must_use]
    pub const fn reborrow(&self) -> GroupedAttentionNorms<'_, A> {
        GroupedAttentionNorms {
            query: self.query.reborrow(),
            key: self.key.reborrow(),
        }
    }
}

/// One-token gated grouped-query attention between the input projections and
/// the output projection: per-head query/key norms, partial rotate-half RoPE at
/// `position`, cache append, causal softmax attention over positions
/// `0..=position` and the sigmoid output gate.
pub trait GroupedAttentionExecutionBackend:
    crate::AttentionSumsBackend + DeviceMemoryBackend
{
    /// Writes key and value of `position` into the cache (rows `0..position`
    /// must already hold the earlier tokens) and `[heads * head_dim]` gated
    /// attention output, the input of the output projection.
    #[allow(
        clippy::too_many_arguments,
        reason = "the operation is the explicit geometry plus its operand views"
    )]
    fn execute_grouped_attention(
        &mut self,
        inputs: GroupedAttentionInputs<'_, Self::Allocation>,
        norms: GroupedAttentionNorms<'_, Self::Allocation>,
        geometry: GroupedAttentionGeometry,
        position: u64,
        cache: GroupedAttentionCache<'_, Self::Allocation>,
        output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError>;

    #[allow(
        clippy::too_many_arguments,
        reason = "the operation is the explicit geometry plus its operand views"
    )]
    fn execute_grouped_attention_selected(
        &mut self,
        inputs: GroupedAttentionInputs<'_, Self::Allocation>,
        norms: GroupedAttentionNorms<'_, Self::Allocation>,
        geometry: GroupedAttentionGeometry,
        position: u64,
        selection: crate::GroupedAttentionSelection<'_, Self::Allocation>,
        cache: GroupedAttentionCache<'_, Self::Allocation>,
        output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError>;

    /// `execute_grouped_attention` of every row, each against its own caches;
    /// no two rows may share a cache.
    fn execute_grouped_attention_rows(
        &mut self,
        norms: &GroupedAttentionNorms<'_, Self::Allocation>,
        geometry: GroupedAttentionGeometry,
        rows: &mut [GroupedAttentionRow<'_, Self::Allocation>],
    ) -> Result<(), BackendError> {
        if rows.is_empty() {
            return Err(invalid(PRIMITIVE, NumericalGeometryFailure::SegmentCount));
        }
        for row in rows.iter_mut() {
            let position = row.position;
            let (inputs, cache, output) = row.parts();
            self.execute_grouped_attention(
                inputs,
                norms.reborrow(),
                geometry,
                position,
                cache,
                output,
            )?;
        }
        Ok(())
    }

    /// `execute_qwen4_indexer_append` of every row, each into its own state.
    fn execute_qwen4_indexer_append_rows(
        &mut self,
        norm: &DeviceAllocationView<'_, Self::Allocation>,
        geometry: crate::Qwen4IndexerGeometry,
        rows: &mut [crate::Qwen4IndexerAppendRow<'_, Self::Allocation>],
    ) -> Result<(), BackendError> {
        if rows.is_empty() {
            return Err(invalid(PRIMITIVE, NumericalGeometryFailure::SegmentCount));
        }
        for row in rows.iter_mut() {
            self.execute_qwen4_indexer_append(
                row.key.reborrow(),
                norm.reborrow(),
                geometry,
                row.position,
                row.state.reborrow(),
            )?;
        }
        Ok(())
    }

    /// `execute_grouped_attention` of the tokens of one sequence at positions
    /// `first, first + 1, ...` against its one cache, in row order: row `r`
    /// writes cache row `first + r` and attends `0..=first + r`.
    fn execute_grouped_attention_sequence(
        &mut self,
        norms: &GroupedAttentionNorms<'_, Self::Allocation>,
        geometry: GroupedAttentionGeometry,
        first: u64,
        rows: &mut [GroupedAttentionSequenceRow<'_, Self::Allocation>],
        mut cache: GroupedAttentionCache<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        if rows.is_empty() {
            return Err(invalid(PRIMITIVE, NumericalGeometryFailure::SegmentCount));
        }
        for (r, row) in rows.iter_mut().enumerate() {
            let position = match sequence_position(first, r) {
                Ok(position) => position,
                Err(e) => return Err(e),
            };
            let inputs = GroupedAttentionInputs {
                gated_query: row.inputs.gated_query.reborrow(),
                key: row.inputs.key.reborrow(),
                value: row.inputs.value.reborrow(),
            };
            let cache = GroupedAttentionCache {
                keys: cache.keys.reborrow(),
                values: cache.values.reborrow(),
            };
            match self.execute_grouped_attention(
                inputs,
                norms.reborrow(),
                geometry,
                position,
                cache,
                row.output.reborrow(),
            ) {
                Ok(()) => {}
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }

    /// `execute_qwen4_indexer_append` of the keys of one sequence at positions
    /// `first, first + 1, ...` into its one state, in order.
    fn execute_qwen4_indexer_append_sequence(
        &mut self,
        norm: &DeviceAllocationView<'_, Self::Allocation>,
        geometry: crate::Qwen4IndexerGeometry,
        first: u64,
        keys: &[DeviceAllocationView<'_, Self::Allocation>],
        mut state: crate::Qwen4IndexerKeys<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        if keys.is_empty() {
            return Err(invalid(PRIMITIVE, NumericalGeometryFailure::SegmentCount));
        }
        for (r, key) in keys.iter().enumerate() {
            let position = match sequence_position(first, r) {
                Ok(position) => position,
                Err(e) => return Err(e),
            };
            match self.execute_qwen4_indexer_append(
                key.reborrow(),
                norm.reborrow(),
                geometry,
                position,
                state.reborrow(),
            ) {
                Ok(()) => {}
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }

    /// `execute_qwen4_indexer_score` of the queries of one sequence at positions
    /// `first, first + 1, ...` against its one pooled keys: row `r` writes its complete
    /// groups to the start of row `r` of `scores`, rows `geometry.groups()` apart.
    #[allow(
        clippy::too_many_arguments,
        reason = "the operation is the explicit geometry plus its operand views"
    )]
    fn execute_qwen4_indexer_score_sequence(
        &mut self,
        queries: &[DeviceAllocationView<'_, Self::Allocation>],
        norm: &DeviceAllocationView<'_, Self::Allocation>,
        geometry: crate::Qwen4IndexerGeometry,
        first: u64,
        pooled: &DeviceAllocationView<'_, Self::Allocation>,
        scores: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        crate::qwen4_indexer::score_sequence(self, queries, norm, geometry, first, pooled, scores)
    }

    /// `execute_grouped_attention_selected` of the tokens of one sequence at positions
    /// `first, first + 1, ...` against its one cache, row `r` with `selections[r]`, in
    /// row order.
    #[allow(
        clippy::too_many_arguments,
        reason = "the operation is the explicit geometry plus its operand views"
    )]
    fn execute_grouped_attention_selected_sequence(
        &mut self,
        norms: &GroupedAttentionNorms<'_, Self::Allocation>,
        geometry: GroupedAttentionGeometry,
        first: u64,
        rows: &mut [GroupedAttentionSequenceRow<'_, Self::Allocation>],
        selections: &[crate::GroupedAttentionSelection<'_, Self::Allocation>],
        cache: GroupedAttentionCache<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        crate::qwen4_indexer::attend_selected_sequence(
            self, norms, geometry, first, rows, selections, cache,
        )
    }

    /// Pool: in-order F32 sum, `/ ratio`, rounded; `(1 + w)` RMS norm (sequential sum); RoPE.
    fn execute_qwen4_indexer_append(
        &mut self,
        key: DeviceAllocationView<'_, Self::Allocation>,
        norm: DeviceAllocationView<'_, Self::Allocation>,
        geometry: crate::Qwen4IndexerGeometry,
        position: u64,
        state: crate::Qwen4IndexerKeys<'_, Self::Allocation>,
    ) -> Result<(), BackendError>;

    /// Group score: in-order head sum of `max(dot, 0)` (sequential unfused dots) / sqrt(head_dim).
    #[allow(
        clippy::too_many_arguments,
        reason = "the operation is the explicit geometry plus its operand views"
    )]
    fn execute_qwen4_indexer_score(
        &mut self,
        query: DeviceAllocationView<'_, Self::Allocation>,
        norm: DeviceAllocationView<'_, Self::Allocation>,
        geometry: crate::Qwen4IndexerGeometry,
        position: u64,
        pooled: DeviceAllocationView<'_, Self::Allocation>,
        scores: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError>;

    /// The indices of the `count` highest of the F32 `scores`, ties to the lower
    /// index (-0.0 ties 0.0), into `groups` as ascending U32. A NaN score is an
    /// error, at the call or at a later device-to-host completion.
    fn execute_qwen4_indexer_select(
        &mut self,
        scores: DeviceAllocationView<'_, Self::Allocation>,
        count: u64,
        groups: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError>;

    /// `execute_qwen4_indexer_select` for `rows` tokens of one sequence at positions
    /// `first, first + 1, ...`, from scores laid out as `execute_qwen4_indexer_score_sequence`
    /// writes them: row `r` takes the best `count` of the groups complete at its position,
    /// all of them when there are fewer, to the start of row `r` of `groups`, `count` apart.
    #[allow(
        clippy::too_many_arguments,
        reason = "the operation is the explicit geometry plus its operand views"
    )]
    fn execute_qwen4_indexer_select_sequence(
        &mut self,
        geometry: crate::Qwen4IndexerGeometry,
        first: u64,
        rows: u64,
        scores: DeviceAllocationView<'_, Self::Allocation>,
        count: u64,
        groups: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        let operands = (scores, groups);
        crate::qwen4_indexer::select_sequence(self, &geometry, first, rows, count, operands)
    }
}

/// Position of row `r` of a same-sequence call starting at `first`.
pub fn sequence_position(first: u64, r: usize) -> Result<u64, BackendError> {
    match u64::try_from(r).ok().and_then(|r| first.checked_add(r)) {
        Some(position) => Ok(position),
        None => Err(invalid(PRIMITIVE, NumericalGeometryFailure::Position)),
    }
}

pub fn validate_grouped_attention<A: DeviceAllocation>(
    device: DeviceId,
    inputs: &GroupedAttentionInputs<'_, A>,
    norms: &GroupedAttentionNorms<'_, A>,
    g: &GroupedAttentionGeometry,
    position: u64,
    cache: &GroupedAttentionCache<'_, A>,
    output: &DeviceAllocationViewMut<'_, A>,
) -> Result<(), BackendError> {
    if position >= g.max_context {
        return Err(invalid(PRIMITIVE, NumericalGeometryFailure::Position));
    }
    let element = match float_weight_bytes(g.weight_dtype) {
        Ok(v) => v,
        Err(e) => return Err(e),
    };
    let sizes = (
        span_bytes(&[g.heads, 2, g.head_dim], 4, PRIMITIVE),
        span_bytes(&[g.kv_heads, g.head_dim], 4, PRIMITIVE),
        span_bytes(&[g.head_dim], element, PRIMITIVE),
        span_bytes(&[g.heads, g.head_dim], 4, PRIMITIVE),
        g.cache_bytes(),
    );
    let (gated, kv, norm, out, cache_bytes) = match sizes {
        (Ok(a), Ok(b), Ok(c), Ok(d), Ok(e)) => (a, b, c, d, e),
        (Err(e), ..) | (_, Err(e), ..) | (_, _, Err(e), ..) => return Err(e),
        (_, _, _, Err(e), _) | (_, _, _, _, Err(e)) => return Err(e),
    };
    match check_reads(
        device,
        &[
            (&inputs.gated_query, gated, 4, NumericalOperand::Query),
            (&inputs.key, kv, 4, NumericalOperand::Key),
            (&inputs.value, kv, 4, NumericalOperand::Value),
            (&norms.query, norm, element, NumericalOperand::NormWeight),
            (&norms.key, norm, element, NumericalOperand::NormWeight),
        ],
    ) {
        Ok(()) => {}
        Err(e) => return Err(e),
    }
    for view in [&cache.keys, &cache.values] {
        match check_mut(device, view, cache_bytes, NumericalOperand::Cache) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
    }
    check_mut(device, output, out, NumericalOperand::Output)
}

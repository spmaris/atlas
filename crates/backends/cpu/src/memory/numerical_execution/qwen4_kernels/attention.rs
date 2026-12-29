use super::*;
use crate::qwen4::{AttentionDims, IndexerDims, attend_token, indexer_append, indexer_scores};
use atlas_backend::{GroupedAttentionSelection, Qwen4IndexerGeometry, Qwen4IndexerKeys};

mod indexer;

impl GroupedAttentionExecutionBackend for ReferenceDeviceMemory {
    fn execute_grouped_attention(
        &mut self,
        inputs: GroupedAttentionInputs<'_, Self::Allocation>,
        norms: GroupedAttentionNorms<'_, Self::Allocation>,
        g: GroupedAttentionGeometry,
        position: u64,
        cache: GroupedAttentionCache<'_, Self::Allocation>,
        output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        match qwen4::validate_grouped_attention(
            self.device.id(),
            &inputs,
            &norms,
            &g,
            position,
            &cache,
            &output,
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        self.grouped(inputs, norms, g, position, None, cache, output)
    }

    fn execute_grouped_attention_selected(
        &mut self,
        inputs: GroupedAttentionInputs<'_, Self::Allocation>,
        norms: GroupedAttentionNorms<'_, Self::Allocation>,
        g: GroupedAttentionGeometry,
        position: u64,
        selection: GroupedAttentionSelection<'_, Self::Allocation>,
        cache: GroupedAttentionCache<'_, Self::Allocation>,
        output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        match qwen4::validate_grouped_attention_selected(
            self.device.id(),
            &inputs,
            &norms,
            &g,
            position,
            &selection,
            &cache,
            &output,
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let visible = match indexer::visible_positions(&selection, position) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        self.grouped(inputs, norms, g, position, Some(visible), cache, output)
    }

    fn execute_qwen4_indexer_append(
        &mut self,
        key: DeviceAllocationView<'_, Self::Allocation>,
        norm: DeviceAllocationView<'_, Self::Allocation>,
        g: Qwen4IndexerGeometry,
        position: u64,
        state: Qwen4IndexerKeys<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        indexer::append(self, key, norm, g, position, state)
    }

    fn execute_qwen4_indexer_score(
        &mut self,
        query: DeviceAllocationView<'_, Self::Allocation>,
        norm: DeviceAllocationView<'_, Self::Allocation>,
        g: Qwen4IndexerGeometry,
        position: u64,
        pooled: DeviceAllocationView<'_, Self::Allocation>,
        scores: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        indexer::score(self, query, norm, g, position, pooled, scores)
    }

    fn execute_qwen4_indexer_select(
        &mut self,
        scores: DeviceAllocationView<'_, Self::Allocation>,
        count: u64,
        groups: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        indexer::select(self, scores, count, groups)
    }
}

impl ReferenceDeviceMemory {
    #[allow(
        clippy::too_many_arguments,
        reason = "one argument per operand of the operation"
    )]
    fn grouped(
        &mut self,
        inputs: GroupedAttentionInputs<'_, ReferenceAllocation>,
        norms: GroupedAttentionNorms<'_, ReferenceAllocation>,
        g: GroupedAttentionGeometry,
        position: u64,
        visible: Option<Vec<usize>>,
        mut cache: GroupedAttentionCache<'_, ReferenceAllocation>,
        mut output: DeviceAllocationViewMut<'_, ReferenceAllocation>,
    ) -> Result<(), BackendError> {
        match output.allocation_mut().require_device() {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let dtype = g.weight_dtype();
        let activations = match (
            read_f32(&inputs.gated_query),
            read_f32(&inputs.key),
            read_f32(&inputs.value),
        ) {
            (Ok(a), Ok(b), Ok(c)) => (a, b, c),
            (Err(e), ..) | (_, Err(e), _) | (_, _, Err(e)) => return Err(e),
        };
        let norm_weights = match (
            read_f32_weights(&norms.query, dtype),
            read_f32_weights(&norms.key, dtype),
        ) {
            (Ok(q), Ok(k)) => (q, k),
            (Err(e), _) | (_, Err(e)) => return Err(e),
        };
        let (mut keys, mut values) = match (
            read_cache_rows(&mut cache.keys, g.precision()),
            read_cache_rows(&mut cache.values, g.precision()),
        ) {
            (Ok(k), Ok(v)) => (k, v),
            (Err(e), _) | (_, Err(e)) => return Err(e),
        };
        let sizes = match (
            usize_of(g.heads()),
            usize_of(g.kv_heads()),
            usize_of(g.head_dim()),
            usize_of(g.rotary_dim()),
            usize_of(position),
        ) {
            (Ok(a), Ok(b), Ok(c), Ok(d), Ok(e)) => (a, b, c, d, e),
            (Err(e), ..) | (_, Err(e), ..) | (_, _, Err(e), ..) | (_, _, _, Err(e), _) => {
                return Err(e);
            }
            (_, _, _, _, Err(e)) => return Err(e),
        };
        let dims = AttentionDims {
            heads: sizes.0,
            kv_heads: sizes.1,
            head_dim: sizes.2,
            rotary_dim: sizes.3,
            epsilon: g.epsilon(),
            rope_base: g.rope_base(),
        };
        let serial = output.allocation_mut().serial;
        let offset = output.offset();
        let bytes = output.length();
        let primitive = Primitive::GroupedAttention;
        match self.numerical_begin(primitive, Stage::Execute, Some(serial), offset, bytes) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let out = attend_token(
            dims,
            &activations.0,
            &activations.1,
            &activations.2,
            &norm_weights.0,
            &norm_weights.1,
            sizes.4,
            visible.as_deref(),
            &mut keys,
            &mut values,
            rounding(g.precision()),
        );
        // Both caches are narrowed before either is written, so that a refused
        // value leaves caches and output as they were.
        let stored = (
            stored_bytes_of(&keys, g.precision()),
            stored_bytes_of(&values, g.precision()),
        );
        let (keys, values) = match stored {
            (Ok(k), Ok(v)) => (k, v),
            (Err(e), _) | (_, Err(e)) => return Err(e),
        };
        for (view, bytes) in [(&mut cache.keys, &keys), (&mut cache.values, &values)] {
            match write_cache_rows(view, bytes) {
                Ok(()) => {}
                Err(e) => return Err(e),
            }
        }
        match write_f32(&mut output, &out) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        self.numerical_finish(primitive, Stage::Execute, Some(serial), offset, bytes)
    }
}

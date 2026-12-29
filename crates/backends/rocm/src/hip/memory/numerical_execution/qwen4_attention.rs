use super::*;
use atlas_backend::implementer::qwen4::{
    validate_grouped_attention, validate_grouped_attention_selected, validate_indexer_score,
};

mod chunk;
mod fast;
mod indexer;
mod rows;
mod split;

pub(in crate::hip::memory) use split::SplitAttentionScratch;

type GroupList = (*const c_void, u64, u64, u64, u64);

/// `source` for the indexer append key, which may be pinned host rows.
fn rows_source(
    view: &DeviceAllocationView<'_, RocmAllocation>,
) -> Result<*const c_void, BackendError> {
    match view.allocation().address() {
        Ok(v) => Ok(v.cast_const()),
        Err(e) => Err(e),
    }
}

/// `destination` for attention keys and values, which may be pinned host rows.
fn rows_destination(
    view: &mut DeviceAllocationViewMut<'_, RocmAllocation>,
) -> Result<*mut c_void, BackendError> {
    view.allocation_mut().address()
}

impl GroupedAttentionExecutionBackend for RocmDeviceMemory {
    fn execute_grouped_attention(
        &mut self,
        inputs: GroupedAttentionInputs<'_, Self::Allocation>,
        norms: GroupedAttentionNorms<'_, Self::Allocation>,
        g: GroupedAttentionGeometry,
        position: u64,
        cache: GroupedAttentionCache<'_, Self::Allocation>,
        output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        match validate_grouped_attention(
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
        match validate_grouped_attention_selected(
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
        let groups = match source(&selection.groups) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let list = (
            groups,
            selection.groups.offset(),
            selection.count,
            selection.ratio,
            selection.tail_start,
        );
        self.grouped(inputs, norms, g, position, Some(list), cache, output)
    }

    fn execute_grouped_attention_rows(
        &mut self,
        norms: &GroupedAttentionNorms<'_, Self::Allocation>,
        g: GroupedAttentionGeometry,
        rows: &mut [atlas_backend::GroupedAttentionRow<'_, Self::Allocation>],
    ) -> Result<(), BackendError> {
        rows::attention_rows(self, norms, g, rows)
    }

    fn execute_qwen4_indexer_append_rows(
        &mut self,
        norm: &DeviceAllocationView<'_, Self::Allocation>,
        g: Qwen4IndexerGeometry,
        rows: &mut [atlas_backend::Qwen4IndexerAppendRow<'_, Self::Allocation>],
    ) -> Result<(), BackendError> {
        rows::append_rows(self, norm, g, rows)
    }

    fn execute_grouped_attention_sequence(
        &mut self,
        norms: &GroupedAttentionNorms<'_, Self::Allocation>,
        g: GroupedAttentionGeometry,
        first: u64,
        rows: &mut [atlas_backend::GroupedAttentionSequenceRow<'_, Self::Allocation>],
        cache: GroupedAttentionCache<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        rows::attention_sequence(self, norms, g, first, rows, cache)
    }

    fn execute_qwen4_indexer_append_sequence(
        &mut self,
        norm: &DeviceAllocationView<'_, Self::Allocation>,
        g: Qwen4IndexerGeometry,
        first: u64,
        keys: &[DeviceAllocationView<'_, Self::Allocation>],
        state: Qwen4IndexerKeys<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        rows::append_sequence(self, norm, g, first, keys, state)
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

    fn execute_qwen4_indexer_score_sequence(
        &mut self,
        queries: &[DeviceAllocationView<'_, Self::Allocation>],
        norm: &DeviceAllocationView<'_, Self::Allocation>,
        g: Qwen4IndexerGeometry,
        first: u64,
        pooled: &DeviceAllocationView<'_, Self::Allocation>,
        scores: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        chunk::score_sequence(self, queries, norm, g, first, pooled, scores)
    }

    fn execute_grouped_attention_selected_sequence(
        &mut self,
        norms: &GroupedAttentionNorms<'_, Self::Allocation>,
        g: GroupedAttentionGeometry,
        first: u64,
        rows: &mut [atlas_backend::GroupedAttentionSequenceRow<'_, Self::Allocation>],
        selections: &[GroupedAttentionSelection<'_, Self::Allocation>],
        cache: GroupedAttentionCache<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        chunk::selected_sequence(self, norms, g, first, rows, selections, cache)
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
    fn execute_qwen4_indexer_select_sequence(
        &mut self,
        g: Qwen4IndexerGeometry,
        first: u64,
        rows: u64,
        scores: DeviceAllocationView<'_, Self::Allocation>,
        count: u64,
        groups: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        indexer::select_sequence(self, &g, first, rows, &scores, count, groups)
    }
}

impl RocmDeviceMemory {
    #[allow(
        clippy::too_many_arguments,
        reason = "one argument per operand of the operation"
    )]
    fn grouped(
        &mut self,
        inputs: GroupedAttentionInputs<'_, RocmAllocation>,
        norms: GroupedAttentionNorms<'_, RocmAllocation>,
        g: GroupedAttentionGeometry,
        position: u64,
        list: Option<GroupList>,
        mut cache: GroupedAttentionCache<'_, RocmAllocation>,
        mut output: DeviceAllocationViewMut<'_, RocmAllocation>,
    ) -> Result<(), BackendError> {
        let activations = match (
            source(&inputs.gated_query),
            source(&inputs.key),
            source(&inputs.value),
        ) {
            (Ok(a), Ok(b), Ok(c)) => (a, b, c),
            (Err(e), ..) | (_, Err(e), _) | (_, _, Err(e)) => return Err(e),
        };
        let (query_norm, key_norm) = match (source(&norms.query), source(&norms.key)) {
            (Ok(a), Ok(b)) => (a, b),
            (Err(e), _) | (_, Err(e)) => return Err(e),
        };
        let (keys_offset, values_offset, output_offset) =
            (cache.keys.offset(), cache.values.offset(), output.offset());
        let targets = match (
            rows_destination(&mut cache.keys),
            rows_destination(&mut cache.values),
            destination(&mut output),
        ) {
            (Ok(a), Ok(b), Ok(c)) => (a, b, c),
            (Err(e), ..) | (_, Err(e), _) | (_, _, Err(e)) => return Err(e),
        };
        let row = [rows::AttentionRowArgument {
            gated_query: rows::at(activations.0, inputs.gated_query.offset()),
            key: rows::at(activations.1, inputs.key.offset()),
            value: rows::at(activations.2, inputs.value.offset()),
            keys: rows::at_mut(targets.0, keys_offset),
            values: rows::at_mut(targets.1, values_offset),
            output: rows::at_mut(targets.2, output_offset),
            position,
        }];
        let selection = list.map(|(groups, offset, count, ratio, tail_start)| {
            (
                [chunk::SelectionArgument {
                    groups: rows::at(groups, offset),
                    count,
                    tail_start,
                }],
                ratio,
            )
        });
        let selections = selection.as_ref().map(|(s, ratio)| (s.as_slice(), *ratio));
        // SAFETY: the callers validated the token and its list, and the views stay borrowed for
        // the call.
        let served = unsafe { fast::attention(self, &norms, &g, &row, selections) };
        match served {
            Ok(true) => return Ok(()),
            Ok(false) => {}
            Err(e) => return Err(e),
        }
        match bind_device(self.ordinal) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        if self
            .split_attention_serves(&g, &row, selections)
            .contains(&true)
        {
            let norms = split::NormPointers {
                query: (query_norm, norms.query.offset()),
                key: (key_norm, norms.key.offset()),
            };
            return self.split_attention(norms, &g, &row, selections, split::RowRelation::Separate);
        }
        let scale = (g.head_dim() as f64).powf(-0.5) as f32;
        let dtype = if g.weight_dtype() == StoredDType::F32 {
            1
        } else {
            2
        };
        // SAFETY: validated geometry proves every activation, norm, cache and output
        // span of an allocation of the bound device, the caches possibly pinned host
        // rows that it addresses, and `position < max_context`; the caches (the row of
        // `position` is written in place) and the output are unique exclusive borrows.
        // Owners survive launch and sync.
        let value = match list {
            // SAFETY: see above.
            None => unsafe {
                ffi::atlas_hip_grouped_attention_v1(
                    activations.0,
                    inputs.gated_query.offset(),
                    activations.1,
                    inputs.key.offset(),
                    activations.2,
                    inputs.value.offset(),
                    query_norm,
                    norms.query.offset(),
                    key_norm,
                    norms.key.offset(),
                    g.heads(),
                    g.kv_heads(),
                    g.head_dim(),
                    g.rotary_dim(),
                    g.epsilon(),
                    g.rope_base(),
                    scale,
                    position,
                    g.max_context(),
                    dtype,
                    u32::from(numerical::rounds_to_bf16(g.precision())),
                    targets.0,
                    keys_offset,
                    targets.1,
                    values_offset,
                    targets.2,
                    output_offset,
                )
            },
            // SAFETY: see above; the group list is a validated span of `count` u32 indices.
            Some((groups, groups_offset, count, ratio, tail_start)) => unsafe {
                ffi::atlas_hip_grouped_attention_selected_v1(
                    activations.0,
                    inputs.gated_query.offset(),
                    activations.1,
                    inputs.key.offset(),
                    activations.2,
                    inputs.value.offset(),
                    query_norm,
                    norms.query.offset(),
                    key_norm,
                    norms.key.offset(),
                    g.heads(),
                    g.kv_heads(),
                    g.head_dim(),
                    g.rotary_dim(),
                    g.epsilon(),
                    g.rope_base(),
                    scale,
                    position,
                    g.max_context(),
                    dtype,
                    u32::from(numerical::rounds_to_bf16(g.precision())),
                    groups,
                    groups_offset,
                    count,
                    ratio,
                    tail_start,
                    targets.0,
                    keys_offset,
                    targets.1,
                    values_offset,
                    targets.2,
                    output_offset,
                )
            },
        };
        status(Primitive::GroupedAttention, Stage::Execute, value)
    }
}

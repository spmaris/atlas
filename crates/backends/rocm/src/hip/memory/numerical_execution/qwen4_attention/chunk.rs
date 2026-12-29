//! The indexer scores and selected-group attention of a chunk of one sequence.

use super::rows::{AttentionRowArgument, at, at_mut, count};
use super::split::{NormPointers, RowRelation, runs};
use super::*;
use atlas_backend::GroupedAttentionSequenceRow;
use atlas_backend::implementer::qwen4::{sequence_position, sequence_scores_row};

/// One row's group list, the pointer advanced by its view offset.
#[repr(C)]
pub(super) struct SelectionArgument {
    pub(super) groups: *const c_void,
    pub(super) count: u64,
    pub(super) tail_start: u64,
}

// Native contract as in `super::rows`.
unsafe extern "C" {
    fn atlas_hip_qwen4_indexer_score_sequence_v1(
        queries: *const *const c_void,
        used: u32,
        norm: *const c_void,
        norm_offset: u64,
        heads: u64,
        head_dim: u64,
        ratio: u64,
        rotary_dim: u64,
        epsilon: f32,
        rope_base: f32,
        groups: u64,
        first: u64,
        dtype: u32,
        bf16_rounding: u32,
        pooled: *const c_void,
        pooled_offset: u64,
        scores: *mut c_void,
        scores_offset: u64,
    ) -> i32;
    fn atlas_hip_grouped_attention_selected_sequence_v1(
        rows: *const AttentionRowArgument,
        selections: *const SelectionArgument,
        used: u32,
        ratio: u64,
        norm_query: *const c_void,
        norm_query_offset: u64,
        norm_key: *const c_void,
        norm_key_offset: u64,
        heads: u64,
        kv_heads: u64,
        head_dim: u64,
        rotary_dim: u64,
        epsilon: f32,
        rope_base: f32,
        scale: f32,
        max_context: u64,
        dtype: u32,
        bf16_rounding: u32,
    ) -> i32;
}

pub(super) fn score_sequence(
    memory: &mut RocmDeviceMemory,
    queries: &[DeviceAllocationView<'_, RocmAllocation>],
    norm: &DeviceAllocationView<'_, RocmAllocation>,
    g: Qwen4IndexerGeometry,
    first: u64,
    pooled: &DeviceAllocationView<'_, RocmAllocation>,
    mut scores: DeviceAllocationViewMut<'_, RocmAllocation>,
) -> Result<(), BackendError> {
    let used = count(queries.len(), NumericalPrimitive::GroupedAttention)?;
    let mut table = Vec::with_capacity(queries.len());
    for (r, query) in queries.iter().enumerate() {
        let position = sequence_position(first, r)?;
        let row = sequence_scores_row(&mut scores, r, queries.len(), &g)?;
        validate_indexer_score(memory.device.id(), query, norm, &g, position, pooled, &row)?;
        table.push(at(source(query)?, query.offset()));
    }
    let scores_offset = scores.offset();
    let target = destination(&mut scores)?;
    let (norm_source, pooled_source) = (source(norm)?, source(pooled)?);
    bind_device(memory.ordinal)?;
    let dtype = if g.weight_dtype() == StoredDType::F32 {
        1
    } else {
        2
    };
    // SAFETY: every row is validated as the one-query call validates it, at its own position
    // and against its own part of `scores`, which is an exclusive borrow of `used` such parts;
    // the query table outlives the call.
    let value = unsafe {
        atlas_hip_qwen4_indexer_score_sequence_v1(
            table.as_ptr(),
            used,
            norm_source,
            norm.offset(),
            g.heads(),
            g.head_dim(),
            g.ratio(),
            g.rotary_dim(),
            g.epsilon(),
            g.rope_base(),
            g.groups(),
            first,
            dtype,
            u32::from(numerical::rounds_to_bf16(g.precision())),
            pooled_source,
            pooled.offset(),
            target,
            scores_offset,
        )
    };
    status(Primitive::GroupedAttention, Stage::Execute, value)
}

pub(super) fn selected_sequence(
    memory: &mut RocmDeviceMemory,
    norms: &GroupedAttentionNorms<'_, RocmAllocation>,
    g: GroupedAttentionGeometry,
    first: u64,
    rows: &mut [GroupedAttentionSequenceRow<'_, RocmAllocation>],
    selections: &[GroupedAttentionSelection<'_, RocmAllocation>],
    mut cache: GroupedAttentionCache<'_, RocmAllocation>,
) -> Result<(), BackendError> {
    let ratio = match selections.first() {
        Some(s) if selections.len() == rows.len() => s.ratio,
        _ => {
            return Err(BackendError::NumericalGeometry {
                primitive: NumericalPrimitive::GroupedAttention,
                reason: NumericalGeometryFailure::SegmentCount,
            });
        }
    };
    let offsets = (cache.keys.offset(), cache.values.offset());
    let keys = at_mut(rows_destination(&mut cache.keys)?, offsets.0);
    let values = at_mut(rows_destination(&mut cache.values)?, offsets.1);
    let mut table = Vec::with_capacity(rows.len());
    let mut lists = Vec::with_capacity(rows.len());
    for (r, (row, s)) in rows.iter_mut().zip(selections).enumerate() {
        let position = sequence_position(first, r)?;
        validate_grouped_attention_selected(
            memory.device.id(),
            &row.inputs,
            norms,
            &g,
            position,
            s,
            &cache,
            &row.output,
        )?;
        if s.ratio != ratio {
            return Err(BackendError::NumericalGeometry {
                primitive: NumericalPrimitive::GroupedAttention,
                reason: NumericalGeometryFailure::KeyCount,
            });
        }
        let output = row.output.offset();
        table.push(AttentionRowArgument {
            gated_query: at(
                source(&row.inputs.gated_query)?,
                row.inputs.gated_query.offset(),
            ),
            key: at(source(&row.inputs.key)?, row.inputs.key.offset()),
            value: at(source(&row.inputs.value)?, row.inputs.value.offset()),
            keys,
            values,
            output: at_mut(destination(&mut row.output)?, output),
            position,
        });
        lists.push(SelectionArgument {
            groups: at(source(&s.groups)?, s.groups.offset()),
            count: s.count,
            tail_start: s.tail_start,
        });
    }
    // SAFETY: every row is validated above against the one cache at consecutive positions, and
    // the views stay borrowed for the call.
    if unsafe { fast::attention(memory, norms, &g, &table, Some((&lists, ratio))) }? {
        return Ok(());
    }
    let (query_norm, key_norm) = (source(&norms.query)?, source(&norms.key)?);
    bind_device(memory.ordinal)?;
    let pointers = NormPointers {
        query: (query_norm, norms.query.offset()),
        key: (key_norm, norms.key.offset()),
    };
    let served = memory.split_attention_serves(&g, &table, Some((&lists, ratio)));
    for (range, serves) in runs(&served) {
        let (part, chosen) = (&table[range.clone()], &lists[range]);
        if serves {
            let chosen = Some((chosen, ratio));
            memory.split_attention(pointers, &g, part, chosen, RowRelation::Sequence)?;
        } else {
            exact_selected_sequence(pointers, &g, part, chosen, ratio)?;
        }
    }
    Ok(())
}

/// The exact kernel over consecutive rows that `selected_sequence` validated.
fn exact_selected_sequence(
    norms: NormPointers,
    g: &GroupedAttentionGeometry,
    table: &[AttentionRowArgument],
    lists: &[SelectionArgument],
    ratio: u64,
) -> Result<(), BackendError> {
    let used = count(table.len(), NumericalPrimitive::GroupedAttention)?;
    let dtype = if g.weight_dtype() == StoredDType::F32 {
        1
    } else {
        2
    };
    // SAFETY: every row is validated as the one-token selected call validates it at its own
    // position against the one cache, group list included; the cache and outputs are exclusive
    // borrows, the positions are consecutive as the native call requires, and both tables
    // outlive the call.
    let value = unsafe {
        atlas_hip_grouped_attention_selected_sequence_v1(
            table.as_ptr(),
            lists.as_ptr(),
            used,
            ratio,
            norms.query.0,
            norms.query.1,
            norms.key.0,
            norms.key.1,
            g.heads(),
            g.kv_heads(),
            g.head_dim(),
            g.rotary_dim(),
            g.epsilon(),
            g.rope_base(),
            (g.head_dim() as f64).powf(-0.5) as f32,
            g.max_context(),
            dtype,
            u32::from(numerical::rounds_to_bf16(g.precision())),
        )
    };
    status(Primitive::GroupedAttention, Stage::Execute, value)
}

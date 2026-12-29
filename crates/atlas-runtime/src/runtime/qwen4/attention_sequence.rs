//! Grouped attention of consecutive tokens of one stream (a draft walk or a
//! prompt chunk), one backend call per kernel for all of them. A chunk that
//! holds prompts of several streams makes those calls once per stream.

use atlas_backend::{
    DeviceAllocationView, GroupedAttentionCache, GroupedAttentionGeometry, GroupedAttentionInputs,
    GroupedAttentionNorms, GroupedAttentionSelection, GroupedAttentionSequenceRow, ModelBackend,
    Qwen4IndexerKeys,
};
use atlas_core::{GroupedAttentionPlan, TensorRole, WeightGroupId};

use super::attention_rows::{StreamCache, attends_all};
use super::host_rows::cache_view;
use super::indexer::SelectedSequence;
use super::kernels::{Kernels, Site, bk, view, view_mut};
use super::row::{Lane, Row};
use super::state::LayerState;
use crate::RuntimeError;

/// Whether `rows` are of one stream at consecutive rising positions.
fn consecutive<A>(rows: &[Row<A>]) -> bool {
    rows.windows(2).all(|pair| {
        pair[1].stream == pair[0].stream && pair[0].current.checked_add(1) == Some(pair[1].current)
    })
}

/// Whether `rows` are of one stream at consecutive rising positions, some past the
/// indexer limit and each with a complete group, so their selections are made
/// together; their input projections then end with the whole indexer projection.
fn selects_together<A>(plan: GroupedAttentionPlan, rows: &[Row<A>]) -> bool {
    let (Some(ix), Some(first)) = (plan.indexer(), rows.first()) else {
        return false;
    };
    consecutive(rows)
        && ix.group_budget() != 0
        && first.current + 1 >= u64::from(ix.ratio)
        && !rows.iter().all(|row| attends_all(plan, row.current))
}

/// What the input projections of rows that `attention_sequences` takes end with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SequenceProjection {
    /// The indexer key, when the plan has an indexer.
    Key,
    /// The whole indexer projection, queries before the key: a stream selects.
    Whole,
}

/// The projection `attention_sequences` needs for `rows`, or `None` when it does
/// not take them: some stream must have several rows, and each stream's rows must
/// be consecutive and either all attend to every earlier position or `selects_together`.
pub(super) fn sequence_projection<A>(
    plan: GroupedAttentionPlan,
    rows: &[Row<A>],
) -> Option<SequenceProjection> {
    if rows.windows(2).all(|pair| pair[0].stream != pair[1].stream) {
        return None;
    }
    let mut projection = SequenceProjection::Key;
    for run in rows.chunk_by(|a, b| a.stream == b.stream) {
        if selects_together(plan, run) {
            projection = SequenceProjection::Whole;
        } else if !consecutive(run) || !run.iter().all(|row| attends_all(plan, row.current)) {
            return None;
        }
    }
    Some(projection)
}

/// `attention_sequence` of each stream's rows in turn. Hands `outs` back
/// untouched when `sequence_projection` does not take the rows.
pub(super) fn attention_sequences<B: ModelBackend>(
    k: &mut Kernels<'_, B>,
    at: (WeightGroupId, GroupedAttentionPlan, usize),
    rows: &mut [Row<B::Allocation>],
    lanes: &mut [Lane<'_, B::Allocation>],
    outs: Vec<Vec<B::Allocation>>,
) -> Result<Option<Vec<Vec<B::Allocation>>>, RuntimeError> {
    let Some(projection) = sequence_projection(at.1, rows) else {
        return Ok(Some(outs));
    };
    let mut outs = outs.into_iter();
    let mut result = Ok(());
    for run in rows.chunk_by_mut(|a, b| a.stream == b.stream) {
        let mut pres: Vec<_> = outs.by_ref().take(run.len()).collect();
        if result.is_ok() {
            result = attention_sequence(k, at, projection, run, lanes, pres);
        } else {
            for pre in &mut pres {
                k.recycle(pre);
            }
        }
    }
    result.map(|()| None)
}

/// Attention of operation `index` for the rows of one stream that
/// `sequence_projection` takes: each row's pre-output-projection result goes to
/// its `block`.
fn attention_sequence<B: ModelBackend>(
    k: &mut Kernels<'_, B>,
    (group, plan, index): (WeightGroupId, GroupedAttentionPlan, usize),
    projection: SequenceProjection,
    rows: &mut [Row<B::Allocation>],
    lanes: &mut [Lane<'_, B::Allocation>],
    mut pres: Vec<Vec<B::Allocation>>,
) -> Result<(), RuntimeError> {
    let lane = rows
        .first()
        .and_then(|row| Some((row.current, lanes.get_mut(row.stream)?)));
    let (mut cache, capacity) = match lane {
        Some((
            first,
            Lane {
                layers, capacity, ..
            },
        )) => match layers.get_mut(index) {
            Some(LayerState::Attention {
                keys,
                values,
                index,
                ..
            }) => (
                StreamCache {
                    keys,
                    values,
                    index: index.as_mut_slice(),
                    position: first,
                },
                *capacity,
            ),
            _ => {
                for pre in &mut pres {
                    k.recycle(pre);
                }
                return Err(RuntimeError::ForwardContract);
            }
        },
        None => {
            for pre in &mut pres {
                k.recycle(pre);
            }
            return Err(RuntimeError::ForwardContract);
        }
    };
    let indexing = Indexing {
        projection,
        selects: selects_together(plan, rows),
    };
    let blocks = k.attention_sequence(group, plan, pres, &mut cache, capacity, indexing)?;
    for (row, block) in rows.iter_mut().zip(blocks) {
        if let Some(spent) = row.block.replace(block) {
            k.put(spent);
        }
    }
    Ok(())
}

/// How one stream's rows use the indexer.
#[derive(Clone, Copy)]
struct Indexing {
    projection: SequenceProjection,
    /// Whether the rows attend selected groups; needs `SequenceProjection::Whole`.
    selects: bool,
}

impl<B: ModelBackend> Kernels<'_, B> {
    /// Indexer key append and attention of every row's token from its projections
    /// `pres` (gated query, key, value and, with an indexer, its key) into the one
    /// stream's `cache`, whose `position` is the first row's; returns each row's
    /// attention output before the output projection. With `selects` each row
    /// attends its selected groups.
    /// Without it the attention may run beside the append, so `pres` goes back to the pool only after both, on every path.
    fn attention_sequence(
        &mut self,
        group: WeightGroupId,
        plan: GroupedAttentionPlan,
        mut pres: Vec<Vec<B::Allocation>>,
        cache: &mut StreamCache<'_, B::Allocation>,
        capacity: u64,
        indexing: Indexing,
    ) -> Result<Vec<B::Allocation>, RuntimeError> {
        let mut outs = Vec::with_capacity(pres.len());
        let mut selected = None;
        let mut result = match plan.indexer() {
            Some(_) => {
                self.index_keys_sequence(group, plan, &pres, cache, capacity, indexing.projection)
            }
            None => Ok(()),
        };
        if result.is_ok() && indexing.selects {
            result = self
                .select_sequence(group, plan, &pres, cache, capacity)
                .map(|lists| selected = Some(lists));
        }
        if result.is_ok() {
            let lists = selected.as_ref();
            result = self.attend_sequence(group, plan, &pres, cache, capacity, lists, &mut outs);
        }
        if let Some(lists) = selected {
            self.put(lists.groups);
        }
        for pre in &mut pres {
            self.recycle(pre);
        }
        match result {
            Ok(()) => Ok(outs),
            Err(e) => {
                self.recycle(&mut outs);
                Err(e)
            }
        }
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "one argument per operand of the call"
    )]
    fn attend_sequence(
        &mut self,
        group: WeightGroupId,
        plan: GroupedAttentionPlan,
        pres: &[Vec<B::Allocation>],
        cache: &mut StreamCache<'_, B::Allocation>,
        capacity: u64,
        selected: Option<&SelectedSequence<B::Allocation>>,
        outs: &mut Vec<B::Allocation>,
    ) -> Result<(), RuntimeError> {
        let head_dim = u64::from(plan.head_dim());
        let query_width = u64::from(plan.heads()) * head_dim;
        let query_norm = self.weight(group, TensorRole::AttentionQueryHeadNormalization)?;
        let key_norm = self.weight(group, TensorRole::AttentionKeyHeadNormalization)?;
        let geometry = bk!(
            self,
            Site::Attention,
            GroupedAttentionGeometry::new(
                u64::from(plan.heads()),
                u64::from(plan.kv_heads()),
                head_dim,
                u64::from(plan.rotary_dim()),
                plan.epsilon(),
                plan.rope_base(),
                capacity,
                self.precision,
                query_norm.dtype,
            )
        );
        for _ in pres {
            outs.push(self.take(Site::Attention, query_width * 4)?);
        }
        let op = self.op;
        let mut rows = Vec::with_capacity(pres.len());
        for (pre, out) in pres.iter().zip(outs.iter_mut()) {
            let [gated_query, key, value, ..] = pre.as_slice() else {
                return Err(RuntimeError::ForwardContract);
            };
            rows.push(GroupedAttentionSequenceRow {
                inputs: GroupedAttentionInputs {
                    gated_query: view(Site::Attention, op, gated_query)?,
                    key: view(Site::Attention, op, key)?,
                    value: view(Site::Attention, op, value)?,
                },
                output: view_mut(Site::Attention, op, out)?,
            });
        }
        let norms = GroupedAttentionNorms {
            query: query_norm.view,
            key: key_norm.view,
        };
        let shared = GroupedAttentionCache {
            keys: cache_view(op, cache.keys, &geometry)?,
            values: cache_view(op, cache.values, &geometry)?,
        };
        let Some(selected) = selected else {
            bk!(
                self,
                Site::Attention,
                self.memory.execute_grouped_attention_sequence(
                    &norms,
                    geometry,
                    cache.position,
                    &mut rows,
                    shared
                )
            );
            return Ok(());
        };
        let mut selections = Vec::with_capacity(selected.lists.len());
        let stride = selected.stride * 4;
        for (offset, (count, tail_start)) in (0_u64..).zip(&selected.lists) {
            let groups = bk!(
                self,
                Site::Attention,
                DeviceAllocationView::new(&selected.groups, offset * stride, count * 4)
            );
            selections.push(GroupedAttentionSelection {
                groups,
                count: *count,
                ratio: selected.ratio,
                tail_start: *tail_start,
            });
        }
        bk!(
            self,
            Site::Attention,
            self.memory.execute_grouped_attention_selected_sequence(
                &norms,
                geometry,
                cache.position,
                &mut rows,
                &selections,
                shared
            )
        );
        Ok(())
    }

    /// Every row's indexer key, the end of its last projection, appended in row order to the stream's tail and pooled keys.
    fn index_keys_sequence(
        &mut self,
        group: WeightGroupId,
        plan: GroupedAttentionPlan,
        pres: &[Vec<B::Allocation>],
        cache: &mut StreamCache<'_, B::Allocation>,
        capacity: u64,
        projection: SequenceProjection,
    ) -> Result<(), RuntimeError> {
        let (geometry, key_norm) = self.indexer_state(group, plan, capacity)?;
        let skipped = match projection {
            SequenceProjection::Whole => geometry.heads() * geometry.head_dim() * 4,
            SequenceProjection::Key => 0,
        };
        let op = self.op;
        let [tail, pooled, ..] = &mut *cache.index else {
            return Err(RuntimeError::ForwardContract);
        };
        let mut keys = Vec::with_capacity(pres.len());
        for pre in pres {
            let [_, _, _, key] = pre.as_slice() else {
                return Err(RuntimeError::ForwardContract);
            };
            keys.push(bk!(
                self,
                Site::Attention,
                DeviceAllocationView::new(key, skipped, geometry.head_dim() * 4)
            ));
        }
        let state = Qwen4IndexerKeys {
            tail: view_mut(Site::Attention, op, tail)?,
            pooled: view_mut(Site::Attention, op, pooled)?,
        };
        bk!(
            self,
            Site::Attention,
            self.memory.execute_qwen4_indexer_append_sequence(
                &key_norm,
                geometry,
                cache.position,
                &keys,
                state
            )
        );
        Ok(())
    }
}

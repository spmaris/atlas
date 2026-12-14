//! Grouped attention of consecutive tokens of one stream (a draft walk), one
//! backend call per kernel for all of them.

use atlas_backend::{
    DeviceAllocationView, GroupedAttentionCache, GroupedAttentionGeometry, GroupedAttentionInputs,
    GroupedAttentionNorms, GroupedAttentionSequenceRow, ModelBackend, Qwen4IndexerGeometry,
    Qwen4IndexerKeys,
};
use atlas_core::{GroupedAttentionPlan, TensorRole, WeightGroupId};

use super::attention_rows::{StreamCache, attends_all};
use super::kernels::{Kernels, Site, bk, view, view_mut};
use super::row::{Lane, Row};
use super::state::LayerState;
use crate::RuntimeError;

/// Attention of operation `index` for rows of one stream at consecutive rising
/// positions that need no indexer selection: each row's pre-output-projection
/// result goes to its `block`. Hands `outs` back untouched when the rows do not
/// qualify.
pub(super) fn attention_sequence<B: ModelBackend>(
    k: &mut Kernels<'_, B>,
    (group, plan, index): (WeightGroupId, GroupedAttentionPlan, usize),
    rows: &mut [Row<B::Allocation>],
    lanes: &mut [Lane<'_, B::Allocation>],
    mut outs: Vec<Vec<B::Allocation>>,
) -> Result<Option<Vec<Vec<B::Allocation>>>, RuntimeError> {
    let Some((stream, first)) = rows.first().map(|row| (row.stream, row.current)) else {
        return Ok(Some(outs));
    };
    let consecutive = rows.len() > 1
        && rows.windows(2).all(|pair| {
            pair[1].stream == stream && pair[0].current.checked_add(1) == Some(pair[1].current)
        })
        && rows.iter().all(|row| attends_all(plan, row.current));
    if !consecutive {
        return Ok(Some(outs));
    }
    let Some(lane) = lanes.get_mut(stream) else {
        return Ok(Some(outs));
    };
    let capacity = lane.capacity;
    let mut cache = match lane.layers.get_mut(index) {
        Some(LayerState::Attention {
            keys,
            values,
            index,
        }) => StreamCache {
            keys,
            values,
            index: index.as_mut_slice(),
            position: first,
        },
        _ => return Ok(Some(outs)),
    };
    let mut xs = Vec::with_capacity(rows.len());
    for row in rows.iter() {
        match row.mixed.as_ref() {
            Some(x) => xs.push(x),
            None => {
                for pre in &mut outs {
                    k.recycle(pre);
                }
                return Err(RuntimeError::ForwardContract);
            }
        }
    }
    let blocks = k.attention_sequence(group, plan, &xs, outs, &mut cache, capacity)?;
    for (row, block) in rows.iter_mut().zip(blocks) {
        if let Some(spent) = row.block.replace(block) {
            k.put(spent);
        }
    }
    Ok(None)
}

impl<B: ModelBackend> Kernels<'_, B> {
    /// Indexer key append and attention of every row's token from its input `xs`
    /// and projections `pres` (gated query, key, value) into the one stream's
    /// `cache`, whose `position` is the first row's; returns each row's attention
    /// output before the output projection. `pres` goes back to the pool on every
    /// path.
    fn attention_sequence(
        &mut self,
        group: WeightGroupId,
        plan: GroupedAttentionPlan,
        xs: &[&B::Allocation],
        mut pres: Vec<Vec<B::Allocation>>,
        cache: &mut StreamCache<'_, B::Allocation>,
        capacity: u64,
    ) -> Result<Vec<B::Allocation>, RuntimeError> {
        let mut outs = Vec::with_capacity(pres.len());
        let mut result = match plan.indexer() {
            Some(_) => self.index_keys_sequence(group, plan, xs, cache, capacity),
            None => Ok(()),
        };
        if result.is_ok() {
            result = self.attend_sequence(group, plan, &pres, cache, capacity, &mut outs);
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

    fn attend_sequence(
        &mut self,
        group: WeightGroupId,
        plan: GroupedAttentionPlan,
        pres: &[Vec<B::Allocation>],
        cache: &mut StreamCache<'_, B::Allocation>,
        capacity: u64,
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
            keys: view_mut(Site::Attention, op, cache.keys)?,
            values: view_mut(Site::Attention, op, cache.values)?,
        };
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
        Ok(())
    }

    /// Every row's indexer key, projected for all of them at once and appended
    /// in row order to the stream's tail and pooled keys.
    fn index_keys_sequence(
        &mut self,
        group: WeightGroupId,
        plan: GroupedAttentionPlan,
        xs: &[&B::Allocation],
        cache: &mut StreamCache<'_, B::Allocation>,
        capacity: u64,
    ) -> Result<(), RuntimeError> {
        let (geometry, key_norm, mut keys) = self.indexer_keys(group, plan, xs, capacity)?;
        let run = self.append_sequence(&key_norm, geometry, &keys, cache);
        self.recycle(&mut keys);
        run
    }

    fn append_sequence(
        &mut self,
        key_norm: &DeviceAllocationView<'_, B::Allocation>,
        geometry: Qwen4IndexerGeometry,
        keys: &[B::Allocation],
        cache: &mut StreamCache<'_, B::Allocation>,
    ) -> Result<(), RuntimeError> {
        let op = self.op;
        let [tail, pooled, ..] = &mut *cache.index else {
            return Err(RuntimeError::ForwardContract);
        };
        let mut views = Vec::with_capacity(keys.len());
        for key in keys {
            views.push(view(Site::Attention, op, key)?);
        }
        let state = Qwen4IndexerKeys {
            tail: view_mut(Site::Attention, op, tail)?,
            pooled: view_mut(Site::Attention, op, pooled)?,
        };
        bk!(
            self,
            Site::Attention,
            self.memory.execute_qwen4_indexer_append_sequence(
                key_norm,
                geometry,
                cache.position,
                &views,
                state
            )
        );
        Ok(())
    }
}

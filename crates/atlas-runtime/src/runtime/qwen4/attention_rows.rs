//! Grouped attention of one token from each of several streams, one backend
//! call per kernel for all of them.

use atlas_backend::{
    DeviceAllocationView, GroupedAttentionCache, GroupedAttentionGeometry, GroupedAttentionInputs,
    GroupedAttentionNorms, GroupedAttentionRow, ModelBackend, Qwen4IndexerAppendRow,
    Qwen4IndexerGeometry, Qwen4IndexerKeys,
};
use atlas_core::{GroupedAttentionPlan, StoredDType, TensorRole, WeightGroupId};

use super::attention_sequence::consecutive;
use super::kernels::{Kernels, Site, Weight, bk, view, view_mut};
use super::lifecycle::need;
use super::row::{Lane, Row};
use super::state::LayerState;
use crate::RuntimeError;

/// One stream's attention state of one layer and the position its token writes.
pub(super) struct StreamCache<'s, A> {
    pub(super) keys: &'s mut A,
    pub(super) values: &'s mut A,
    pub(super) index: &'s mut [A],
    pub(super) position: u64,
}

/// Whether the token at `position` attends to every earlier position, so no
/// indexer selection is needed.
pub(super) fn attends_all(plan: GroupedAttentionPlan, position: u64) -> bool {
    match plan.indexer() {
        None => true,
        Some(ix) if ix.ratio == 0 => false,
        Some(ix) => (position + 1) / u64::from(ix.ratio) <= u64::from(ix.group_budget()),
    }
}

/// Whether `rows` are of distinct, rising streams.
fn rising<A>(rows: &[Row<A>]) -> bool {
    rows.len() > 1 && rows.windows(2).all(|pair| pair[0].stream < pair[1].stream)
}

/// Whether `attention_streams` or `attention_sequence` may take `rows`; their
/// input projections then end with the indexer key.
pub(super) fn attends_together<A>(plan: GroupedAttentionPlan, rows: &[Row<A>]) -> bool {
    (rising(rows) || consecutive(rows)) && rows.iter().all(|row| attends_all(plan, row.current))
}

/// Attention of operation `index` for rows of distinct, rising streams that share a
/// capacity and need no indexer selection: each row's pre-output-projection result goes
/// to its `block`. Hands `outs` back untouched when the rows do not qualify.
pub(super) fn attention_streams<B: ModelBackend>(
    k: &mut Kernels<'_, B>,
    (group, plan, index): (WeightGroupId, GroupedAttentionPlan, usize),
    rows: &mut [Row<B::Allocation>],
    lanes: &mut [Lane<'_, B::Allocation>],
    outs: Vec<Vec<B::Allocation>>,
) -> Result<Option<Vec<Vec<B::Allocation>>>, RuntimeError> {
    if !rising(rows) {
        return Ok(Some(outs));
    }
    let mut caches = Vec::with_capacity(rows.len());
    let mut capacity = None;
    let mut wanted = rows.iter().peekable();
    for (stream, lane) in lanes.iter_mut().enumerate() {
        let Some(row) = wanted.peek() else { break };
        if row.stream != stream {
            continue;
        }
        let position = row.current;
        wanted.next();
        if *capacity.get_or_insert(lane.capacity) != lane.capacity || !attends_all(plan, position) {
            return Ok(Some(outs));
        }
        match lane.layers.get_mut(index) {
            Some(LayerState::Attention {
                keys,
                values,
                index,
            }) => caches.push(StreamCache {
                keys,
                values,
                index: index.as_mut_slice(),
                position,
            }),
            _ => return Ok(Some(outs)),
        }
    }
    let (Some(capacity), true) = (capacity, caches.len() == rows.len()) else {
        return Ok(Some(outs));
    };
    let blocks = k.attention_streams(group, plan, outs, &mut caches, capacity)?;
    for (row, block) in rows.iter_mut().zip(blocks) {
        if let Some(spent) = row.block.replace(block) {
            k.put(spent);
        }
    }
    Ok(None)
}

impl<'a, B: ModelBackend> Kernels<'a, B> {
    /// Indexer key append and attention of every stream's token from its
    /// projections `pres` (gated query, key, value and, with an indexer, its key);
    /// returns each stream's attention output before the output projection. The
    /// attention may run beside the append, so `pres` goes back to the pool only
    /// after both, on every path.
    fn attention_streams(
        &mut self,
        group: WeightGroupId,
        plan: GroupedAttentionPlan,
        mut pres: Vec<Vec<B::Allocation>>,
        caches: &mut [StreamCache<'_, B::Allocation>],
        capacity: u64,
    ) -> Result<Vec<B::Allocation>, RuntimeError> {
        let mut outs = Vec::with_capacity(pres.len());
        let mut result = match plan.indexer() {
            Some(_) => self.index_keys_streams(group, plan, &pres, caches, capacity),
            None => Ok(()),
        };
        if result.is_ok() {
            result = self.attend_streams(group, plan, &pres, caches, capacity, &mut outs);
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

    fn attend_streams(
        &mut self,
        group: WeightGroupId,
        plan: GroupedAttentionPlan,
        pres: &[Vec<B::Allocation>],
        caches: &mut [StreamCache<'_, B::Allocation>],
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
        for ((pre, cache), out) in pres.iter().zip(caches.iter_mut()).zip(outs.iter_mut()) {
            let [gated_query, key, value, ..] = pre.as_slice() else {
                return Err(RuntimeError::ForwardContract);
            };
            rows.push(GroupedAttentionRow {
                inputs: GroupedAttentionInputs {
                    gated_query: view(Site::Attention, op, gated_query)?,
                    key: view(Site::Attention, op, key)?,
                    value: view(Site::Attention, op, value)?,
                },
                position: cache.position,
                cache: GroupedAttentionCache {
                    keys: view_mut(Site::Attention, op, cache.keys)?,
                    values: view_mut(Site::Attention, op, cache.values)?,
                },
                output: view_mut(Site::Attention, op, out)?,
            });
        }
        let norms = GroupedAttentionNorms {
            query: query_norm.view,
            key: key_norm.view,
        };
        bk!(
            self,
            Site::Attention,
            self.memory
                .execute_grouped_attention_rows(&norms, geometry, &mut rows)
        );
        Ok(())
    }

    /// Every stream's indexer key, the last of its projections, appended to its
    /// own tail and pooled keys.
    fn index_keys_streams(
        &mut self,
        group: WeightGroupId,
        plan: GroupedAttentionPlan,
        pres: &[Vec<B::Allocation>],
        caches: &mut [StreamCache<'_, B::Allocation>],
        capacity: u64,
    ) -> Result<(), RuntimeError> {
        let (geometry, key_norm) = self.indexer_state(group, plan, capacity)?;
        let op = self.op;
        let mut rows = Vec::with_capacity(pres.len());
        for (pre, cache) in pres.iter().zip(caches.iter_mut()) {
            let ([_, _, _, key], [tail, pooled, ..]) = (pre.as_slice(), &mut *cache.index) else {
                return Err(RuntimeError::ForwardContract);
            };
            rows.push(Qwen4IndexerAppendRow {
                key: view(Site::Attention, op, key)?,
                position: cache.position,
                state: Qwen4IndexerKeys {
                    tail: view_mut(Site::Attention, op, tail)?,
                    pooled: view_mut(Site::Attention, op, pooled)?,
                },
            });
        }
        bk!(
            self,
            Site::Attention,
            self.memory
                .execute_qwen4_indexer_append_rows(&key_norm, geometry, &mut rows)
        );
        Ok(())
    }

    /// The key rows of the indexer projection as a member of the attention's
    /// input projections.
    pub(super) fn indexer_key_weight(
        &self,
        group: WeightGroupId,
        plan: GroupedAttentionPlan,
    ) -> Result<(Weight<'a, B::Allocation>, u64), RuntimeError> {
        let ix = need(plan.indexer())?;
        let (heads, head_dim) = (u64::from(ix.heads), u64::from(ix.head_dim));
        let hidden = plan.hidden_size();
        let weight = self.weight(group, TensorRole::IndexerQueryKeyWeight)?;
        let element = match weight.dtype {
            StoredDType::Bf16 => 2_u64,
            StoredDType::F32 => 4_u64,
            StoredDType::I8 => 1_u64,
            _ => return Err(RuntimeError::ForwardContract),
        };
        // The key rows follow the query heads' rows; each row is its own dot product.
        let key_weight = Weight {
            view: bk!(
                self,
                Site::Attention,
                DeviceAllocationView::new(
                    weight.view.allocation(),
                    weight.view.offset() + heads * head_dim * hidden * element,
                    head_dim * hidden * element,
                )
            ),
            dtype: weight.dtype,
            shape: weight.shape,
            scales: bk!(
                self,
                Site::Attention,
                weight.row_scales(heads * head_dim, head_dim)
            ),
        };
        Ok((key_weight, head_dim))
    }

    /// The whole indexer projection (query rows, then the key's) as such a member.
    pub(super) fn indexer_weight(
        &self,
        group: WeightGroupId,
        plan: GroupedAttentionPlan,
    ) -> Result<(Weight<'a, B::Allocation>, u64), RuntimeError> {
        let ix = need(plan.indexer())?;
        let rows = (u64::from(ix.heads) + 1) * u64::from(ix.head_dim);
        let weight = self.weight(group, TensorRole::IndexerQueryKeyWeight)?;
        Ok((weight, rows))
    }

    /// The indexer geometry and the key norm.
    pub(super) fn indexer_state(
        &self,
        group: WeightGroupId,
        plan: GroupedAttentionPlan,
        capacity: u64,
    ) -> Result<
        (
            Qwen4IndexerGeometry,
            DeviceAllocationView<'a, B::Allocation>,
        ),
        RuntimeError,
    > {
        let ix = need(plan.indexer())?;
        let key_norm = self.weight(group, TensorRole::IndexerKeyNormalization)?;
        let geometry = bk!(
            self,
            Site::Attention,
            Qwen4IndexerGeometry::new(
                u64::from(ix.heads),
                u64::from(ix.head_dim),
                u64::from(ix.ratio),
                u64::from(plan.rotary_dim()),
                plan.epsilon(),
                plan.rope_base(),
                ix.groups(capacity),
                self.precision,
                key_norm.dtype,
            )
        );
        Ok((geometry, key_norm.view))
    }
}

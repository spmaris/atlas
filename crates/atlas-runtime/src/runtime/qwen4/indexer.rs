use atlas_backend::{
    DeviceAllocationView, DeviceAllocationViewMut, ModelBackend, Qwen4IndexerGeometry,
    Qwen4IndexerKeys,
};
use atlas_core::{GroupedAttentionPlan, TensorRole, WeightGroupId};

use super::attention_rows::StreamCache;
use super::kernels::{Kernels, Site, bk, step, undo, undo_bk, view, view_mut};
use super::lifecycle::need;
use super::row_buffers::part_mut;
use crate::RuntimeError;

pub(super) struct Selected<A> {
    pub(super) groups: A,
    pub(super) count: u64,
    pub(super) ratio: u64,
    pub(super) tail_start: u64,
}

/// The group lists of consecutive tokens of one sequence, one buffer: row `r`'s
/// `(count, tail_start)` of `lists` starts `r * stride` groups in.
pub(super) struct SelectedSequence<A> {
    pub(super) groups: A,
    pub(super) stride: u64,
    pub(super) ratio: u64,
    pub(super) lists: Vec<(u64, u64)>,
}

impl<B: ModelBackend> Kernels<'_, B> {
    /// The group lists of tokens of one sequence at consecutive positions from
    /// `cache.position`, all of whose keys are appended and whose indexer
    /// projections (queries, then key) end their `pres`, each with a complete group.
    /// Scored and selected on the device without a wait: a row takes the budget's best
    /// of the groups complete at its own position, or all of them within the budget.
    pub(super) fn select_sequence(
        &mut self,
        group: WeightGroupId,
        plan: GroupedAttentionPlan,
        pres: &[Vec<B::Allocation>],
        cache: &mut StreamCache<'_, B::Allocation>,
        capacity: u64,
    ) -> Result<SelectedSequence<B::Allocation>, RuntimeError> {
        let ix = need(plan.indexer())?;
        let ratio = u64::from(ix.ratio);
        let budget = u64::from(ix.group_budget());
        let first = cache.position;
        let rows = pres.len() as u64;
        // The groups up to the last row's, one row of scores apart.
        let (geometry, _) = self.indexer_state(group, plan, first + rows)?;
        let [_, pooled, ..] = &mut *cache.index else {
            return Err(RuntimeError::ForwardContract);
        };
        // Sized by the capacity and the most rows so that the pool sees one length.
        let room = self.row_room(pres.len());
        let mut scores = step!(self.take(Site::Attention, room * ix.groups(capacity) * 4));
        let mut groups = match self.take(Site::Attention, room * budget * 4) {
            Ok(a) => a,
            Err(e) => {
                self.put(scores);
                return Err(e);
            }
        };
        let selected = self
            .score_sequence(group, (geometry, first), pres, pooled, &mut scores)
            .and_then(|()| {
                self.pick_sequence((geometry, first), rows, budget, &scores, &mut groups)
            });
        // Launches keep their order, so a later user of the pooled buffer runs after these.
        self.put(scores);
        if let Err(e) = selected {
            self.put(groups);
            return Err(e);
        }
        let lists = (1..=rows).map(|row| {
            let complete = (first + row) / ratio;
            (complete.min(budget), complete * ratio)
        });
        Ok(SelectedSequence {
            groups,
            stride: budget,
            ratio,
            lists: lists.collect(),
        })
    }

    /// Each row's group list from its row of `scores`, `budget` entries apart in `groups`.
    fn pick_sequence(
        &mut self,
        (geometry, first): (Qwen4IndexerGeometry, u64),
        rows: u64,
        budget: u64,
        scores: &B::Allocation,
        groups: &mut B::Allocation,
    ) -> Result<(), RuntimeError> {
        let scored = bk!(
            self,
            Site::Attention,
            DeviceAllocationView::new(scores, 0, rows * geometry.groups() * 4)
        );
        let target = part_mut(Site::Attention, self.op, groups, rows * budget * 4)?;
        bk!(
            self,
            Site::Attention,
            self.memory.execute_qwen4_indexer_select_sequence(
                geometry, first, rows, scored, budget, target
            )
        );
        Ok(())
    }

    /// The group scores of the queries of `pres`, at positions from `first`, into `scores`.
    fn score_sequence(
        &mut self,
        group: WeightGroupId,
        (geometry, first): (Qwen4IndexerGeometry, u64),
        pres: &[Vec<B::Allocation>],
        pooled: &mut B::Allocation,
        scores: &mut B::Allocation,
    ) -> Result<(), RuntimeError> {
        let query_norm = self.weight(group, TensorRole::IndexerQueryNormalization)?;
        let width = geometry.heads() * geometry.head_dim() * 4;
        let mut queries = Vec::with_capacity(pres.len());
        for pre in pres {
            let [_, _, _, projected] = pre.as_slice() else {
                return Err(RuntimeError::ForwardContract);
            };
            queries.push(bk!(
                self,
                Site::Attention,
                DeviceAllocationView::new(projected, 0, width)
            ));
        }
        let length = bk!(self, Site::Attention, geometry.pooled_bytes());
        let pooled = bk!(
            self,
            Site::Attention,
            DeviceAllocationView::new(&*pooled, 0, length)
        );
        let bytes = pres.len() as u64 * geometry.groups() * 4;
        let target = bk!(
            self,
            Site::Attention,
            DeviceAllocationViewMut::new(&mut *scores, 0, bytes)
        );
        bk!(
            self,
            Site::Attention,
            self.memory.execute_qwen4_indexer_score_sequence(
                &queries,
                &query_norm.view,
                geometry,
                first,
                &pooled,
                target
            )
        );
        Ok(())
    }

    pub(super) fn index_keys(
        &mut self,
        group: WeightGroupId,
        plan: GroupedAttentionPlan,
        x: &B::Allocation,
        index: &mut [B::Allocation],
        capacity: u64,
        position: u64,
    ) -> Result<Option<Selected<B::Allocation>>, RuntimeError> {
        let (Some(ix), [tail, pooled, scores]) = (plan.indexer(), index) else {
            return Err(RuntimeError::ForwardContract);
        };
        let (heads, head_dim, ratio) = (
            u64::from(ix.heads),
            u64::from(ix.head_dim),
            u64::from(ix.ratio),
        );
        let hidden = plan.hidden_size();
        let complete = (position + 1) / ratio;
        let limited = complete > u64::from(ix.group_budget());
        let weight = step!(self.weight(group, TensorRole::IndexerQueryKeyWeight));
        let key_norm = step!(self.weight(group, TensorRole::IndexerKeyNormalization));
        // Each row is its own dot product, so key-only rows equal the full projection's key part.
        let (row0, rows) = match limited {
            true => (0, (heads + 1) * head_dim),
            false => (heads * head_dim, head_dim),
        };
        let projected = step!(self.lin(x, &weight, row0, rows, hidden));
        let mut held = vec![projected];
        let geometry = undo_bk!(
            self,
            held,
            Site::Attention,
            Qwen4IndexerGeometry::new(
                heads,
                head_dim,
                ratio,
                u64::from(plan.rotary_dim()),
                plan.epsilon(),
                plan.rope_base(),
                ix.groups(capacity),
                self.precision,
                key_norm.dtype,
            )
        );
        let key = undo_bk!(
            self,
            held,
            Site::Attention,
            DeviceAllocationView::new(&held[0], (rows - head_dim) * 4, head_dim * 4)
        );
        let state = Qwen4IndexerKeys {
            tail: undo!(self, held, view_mut(Site::Attention, self.op, tail)),
            pooled: undo!(self, held, view_mut(Site::Attention, self.op, pooled)),
        };
        undo_bk!(
            self,
            held,
            Site::Attention,
            self.memory
                .execute_qwen4_indexer_append(key, key_norm.view, geometry, position, state)
        );
        if !limited {
            self.recycle(&mut held);
            return Ok(None);
        }
        let query_norm = undo!(
            self,
            held,
            self.weight(group, TensorRole::IndexerQueryNormalization)
        );
        let query = undo_bk!(
            self,
            held,
            Site::Attention,
            DeviceAllocationView::new(&held[0], 0, heads * head_dim * 4)
        );
        let pooled_view = undo!(self, held, view(Site::Attention, self.op, pooled));
        let scores_view = undo!(self, held, view_mut(Site::Attention, self.op, scores));
        undo_bk!(
            self,
            held,
            Site::Attention,
            self.memory.execute_qwen4_indexer_score(
                query,
                query_norm.view,
                geometry,
                position,
                pooled_view,
                scores_view
            )
        );
        self.recycle(&mut held);
        // Selected on the device: the decode step neither waits nor reads back.
        let count = u64::from(ix.group_budget());
        let mut groups = step!(self.take(Site::Attention, count * 4));
        let scored = undo_bk!(
            self,
            held + groups,
            Site::Attention,
            DeviceAllocationView::new(&*scores, 0, complete * 4)
        );
        let selected = view_mut(Site::Attention, self.op, &mut groups).and_then(|target| {
            self.memory
                .execute_qwen4_indexer_select(scored, count, target)
                .map_err(|e| Site::Attention.err(self.op, e))
        });
        if let Err(e) = selected {
            self.put(groups);
            return Err(e);
        }
        Ok(Some(Selected {
            groups,
            count,
            ratio,
            tail_start: complete * ratio,
        }))
    }
}

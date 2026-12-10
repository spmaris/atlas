use atlas_backend::{DeviceAllocationView, ModelBackend, Qwen4IndexerGeometry, Qwen4IndexerKeys};
use atlas_core::{GroupedAttentionPlan, TensorRole, WeightGroupId};

use super::kernels::{Kernels, Site, bk, step, undo, undo_bk, view, view_mut};
use crate::RuntimeError;

pub(super) struct Selected<A> {
    pub(super) groups: A,
    pub(super) count: u64,
    pub(super) ratio: u64,
    pub(super) tail_start: u64,
}

/// Top `count` groups, ties to the lower index (NaN compares equal), ascending: the oracle's rule.
fn select_groups(scores: &[f32], count: usize) -> Vec<usize> {
    let mut index: Vec<usize> = (0..scores.len()).collect();
    index.sort_by(|a, b| {
        let by_score = scores[*b].partial_cmp(&scores[*a]);
        by_score.unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(b))
    });
    index.truncate(count);
    index.sort_unstable();
    index
}

impl<B: ModelBackend> Kernels<'_, B> {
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
        let count = complete as usize;
        let mut host = step!(self.host_f32(count));
        bk!(self, Site::Attention, self.memory.wait());
        let read = bk!(
            self,
            Site::Attention,
            DeviceAllocationView::new(&*scores, 0, complete * 4)
        );
        bk!(
            self,
            Site::Attention,
            self.memory.read_f32_slice(read, &mut host)
        );
        let chosen = select_groups(&host, ix.group_budget() as usize);
        let bytes: Vec<u8> = chosen
            .iter()
            .flat_map(|g| (*g as u32).to_le_bytes())
            .collect();
        let groups = step!(self.upload(Site::Attention, &bytes));
        Ok(Some(Selected {
            groups,
            count: chosen.len() as u64,
            ratio,
            tail_start: complete * ratio,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::select_groups;

    #[test]
    fn selection_prefers_high_scores_then_low_indices_and_returns_them_ascending() {
        let scores = [0.5, 2.0, 0.5, -0.0, 0.0, 2.0];
        assert_eq!(select_groups(&scores, 3), vec![0, 1, 5]);
        assert_eq!(select_groups(&scores, 5), vec![0, 1, 2, 3, 5]);
        assert_eq!(select_groups(&[0.0, -0.0], 1), vec![0]);
    }
}

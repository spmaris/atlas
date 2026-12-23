use atlas_backend::{
    DeviceAllocationView, DeviceAllocationViewMut, ModelBackend, Qwen4IndexerGeometry,
    Qwen4IndexerKeys,
};
use atlas_core::{GroupedAttentionPlan, TensorRole, WeightGroupId};

use super::attention_rows::StreamCache;
use super::kernels::{Kernels, Site, bk, step, undo, undo_bk, view, view_mut};
use super::lifecycle::need;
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

/// Top `count` groups into `chosen`, ties to the lower index (NaN compares equal), ascending:
/// the oracle's rule. A partial selection with `keys` as scratch, linear in the scores.
pub(super) fn select_groups_into(
    scores: &[f32],
    count: usize,
    keys: &mut Vec<u64>,
    chosen: &mut Vec<usize>,
) {
    chosen.clear();
    if count >= scores.len() {
        chosen.extend(0..scores.len());
        return;
    }
    // NaN leaves no total order to select by; such a row keeps the full sort's result.
    if scores.iter().any(|s| s.is_nan()) {
        chosen.extend(sorted_groups(scores, count));
        return;
    }
    let Some(last) = count.checked_sub(1) else {
        return;
    };
    keys.clear();
    keys.extend(scores.iter().enumerate().map(|(i, s)| rank(*s, i)));
    let threshold = *keys.select_nth_unstable(last).1;
    let ranked = scores.iter().enumerate().map(|(i, s)| (i, rank(*s, i)));
    chosen.extend(ranked.filter(|(_, r)| *r <= threshold).map(|(i, _)| i));
}

/// A higher score, then a lower index, gives a smaller rank. Not defined for NaN.
fn rank(score: f32, index: usize) -> u64 {
    // Adding zero turns -0.0 into 0.0, so the two tie.
    let bits = (score + 0.0).to_bits();
    let ascending = match bits >> 31 {
        0 => bits | 0x8000_0000,
        _ => !bits,
    };
    (u64::from(!ascending) << 32) | index as u64
}

pub(super) fn sorted_groups(scores: &[f32], count: usize) -> Vec<usize> {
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
    /// The group lists of tokens of one sequence at consecutive positions from
    /// `cache.position`, all of whose keys are appended and whose indexer
    /// projections (queries, then key) end their `pres`. The rows past the budget
    /// are scored in one launch and read back once; the rows before them take every
    /// complete group. A row only sees the groups complete at its own position.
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
        let complete = |row: u64| (first + row + 1) / ratio;
        // Positions rise, so the rows past the budget are the last ones.
        let unlimited = (0..rows).take_while(|r| complete(*r) <= budget).count() as u64;
        // The groups up to the last row's, one row of scores apart.
        let (geometry, _) = self.indexer_state(group, plan, first + rows)?;
        let stride = geometry.groups();
        let [_, pooled, ..] = &mut *cache.index else {
            return Err(RuntimeError::ForwardContract);
        };
        let mut host = step!(self.host_f32(((rows - unlimited) * stride) as usize));
        // Sized by the capacity so that the pool sees one length per row count.
        let mut scores = step!(self.take(Site::Attention, rows * ix.groups(capacity) * 4));
        let scored = self.score_sequence(
            group,
            (geometry, first + unlimited),
            &pres[unlimited as usize..],
            pooled,
            &mut scores,
            &mut host,
        );
        self.put(scores);
        scored?;
        // Every list takes a whole budget, so the upload length is one per row count.
        let mut bytes = vec![0_u8; (rows * budget * 4) as usize];
        let mut lists = Vec::with_capacity(pres.len());
        let mut scored = host.chunks(stride as usize);
        let (mut keys, mut chosen) = (Vec::new(), Vec::new());
        for (row, list) in (0..rows).zip(bytes.chunks_mut((budget * 4) as usize)) {
            let groups = complete(row) as usize;
            match row < unlimited {
                true => {
                    chosen.clear();
                    chosen.extend(0..groups);
                }
                false => {
                    let scores = need(scored.next().and_then(|s| s.get(..groups)))?;
                    select_groups_into(scores, budget as usize, &mut keys, &mut chosen);
                }
            }
            for (slot, g) in list.chunks_mut(4).zip(&chosen) {
                slot.copy_from_slice(&(*g as u32).to_le_bytes());
            }
            lists.push((chosen.len() as u64, complete(row) * ratio));
        }
        let groups = step!(self.upload(Site::Attention, &bytes));
        Ok(SelectedSequence {
            groups,
            stride: budget,
            ratio,
            lists,
        })
    }

    /// The group scores of the queries of `pres`, at positions from `first`, into
    /// `scores` and `host`, after one device wait.
    fn score_sequence(
        &mut self,
        group: WeightGroupId,
        (geometry, first): (Qwen4IndexerGeometry, u64),
        pres: &[Vec<B::Allocation>],
        pooled: &mut B::Allocation,
        scores: &mut B::Allocation,
        host: &mut [f32],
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
        let pooled = bk!(
            self,
            Site::Attention,
            DeviceAllocationView::new(&*pooled, 0, geometry.groups() * geometry.head_dim() * 4)
        );
        let bytes = host.len() as u64 * 4;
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
        bk!(self, Site::Attention, self.memory.wait());
        let read = bk!(
            self,
            Site::Attention,
            DeviceAllocationView::new(&*scores, 0, bytes)
        );
        bk!(
            self,
            Site::Attention,
            self.memory.read_f32_slice(read, host)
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

#[cfg(test)]
mod tests {
    use super::select_groups_into;

    fn select_groups(scores: &[f32], count: usize) -> Vec<usize> {
        let mut chosen = Vec::new();
        select_groups_into(scores, count, &mut Vec::new(), &mut chosen);
        chosen
    }

    #[test]
    fn selection_prefers_high_scores_then_low_indices_and_returns_them_ascending() {
        let scores = [0.5, 2.0, 0.5, -0.0, 0.0, 2.0];
        assert_eq!(select_groups(&scores, 3), vec![0, 1, 5]);
        assert_eq!(select_groups(&scores, 5), vec![0, 1, 2, 3, 5]);
        assert_eq!(select_groups(&[0.0, -0.0], 1), vec![0]);
    }
}

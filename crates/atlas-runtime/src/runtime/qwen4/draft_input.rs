use atlas_backend::{DeviceAllocation, ModelBackend};
use atlas_core::{OperationKind, StoredDType, TensorRole, WeightGroupId};

use super::kernels::{Kernels, step};
use super::lifecycle::need;
use super::rows_calls::Pair;
use super::state::Scratch;
use super::walk::{Row, Shared};
use crate::{Runtime, RuntimeError};

/// The draft input's normalization weights as F32 `1 + w` values on the
/// device, uploaded once: the embedding's over the model width, the streams'
/// over every stream in turn.
pub(crate) struct DraftNorms<A> {
    pub(super) embedding: A,
    pub(super) hidden: A,
    pub(super) epsilon: f32,
}

impl<B: ModelBackend> Kernels<'_, B> {
    /// The draft head's input streams of every row from its trunk `kept`
    /// streams and the embedding row of its next token:
    /// `r(h_proj(hn_s) + e_proj(en))` for every stream `s`. Every row's
    /// normalizations, projections and sums go in one call each, with each
    /// result what a single row's call gives.
    pub(super) fn draft_inputs(
        &mut self,
        group: WeightGroupId,
        norms: &DraftNorms<B::Allocation>,
        kept: &[&B::Allocation],
        rows: &[&[u8]],
        hidden: u64,
        dtype: StoredDType,
    ) -> Result<Vec<B::Allocation>, RuntimeError> {
        let width = hidden * 4;
        let streams = match kept.first() {
            Some(first) => first.byte_len() / width.max(1),
            None => return Ok(Vec::new()),
        };
        if streams == 0
            || kept.len() != rows.len()
            || kept.iter().any(|k| k.byte_len() != streams * width)
            || norms.hidden.byte_len() != streams * width
        {
            return Err(RuntimeError::ForwardContract);
        }
        let mut embedded = Vec::with_capacity(rows.len());
        for row in rows {
            match self.embed(row, hidden, 1, dtype) {
                Ok(a) => embedded.push(a),
                Err(e) => {
                    self.recycle(&mut embedded);
                    return Err(e);
                }
            }
        }
        let result = self.draft_inputs_from(group, norms, kept, &embedded, hidden, streams);
        self.recycle(&mut embedded);
        result
    }

    fn draft_inputs_from(
        &mut self,
        group: WeightGroupId,
        norms: &DraftNorms<B::Allocation>,
        kept: &[&B::Allocation],
        embedded: &[B::Allocation],
        hidden: u64,
        streams: u64,
    ) -> Result<Vec<B::Allocation>, RuntimeError> {
        let width = hidden * 4;
        let e_proj = self.weight(group, TensorRole::DraftEmbeddingProjection)?;
        let h_proj = self.weight(group, TensorRole::DraftHiddenProjection)?;
        // Every row's embedding norm, then every row's stream norms in turn.
        let mut items = Vec::with_capacity(embedded.len() * (1 + streams as usize));
        for e in embedded {
            items.push((e, 0, &norms.embedding, 0));
        }
        for k in kept {
            for s in 0..streams {
                items.push((*k, s * width, &norms.hidden, s * width));
            }
        }
        let mut normed = self.rms_rows(&items, hidden, norms.epsilon)?;
        let mut pairs: Vec<Pair<'_, '_, B::Allocation>> = Vec::with_capacity(normed.len());
        for (n, x) in normed.iter().enumerate() {
            pairs.push((x, if n < embedded.len() { &e_proj } else { &h_proj }, 0));
        }
        let projected = self.lin_pairs(&pairs, hidden, hidden);
        drop(pairs);
        self.recycle(&mut normed);
        let mut projected = projected?;
        let (e, h) = projected.split_at(embedded.len());
        let lefts: Vec<&B::Allocation> = h.iter().collect();
        let mut rights = Vec::with_capacity(h.len());
        for row in e {
            for _ in 0..streams {
                rights.push(row);
            }
        }
        let out = self.add_rows(&lefts, &rights, hidden, streams as usize);
        drop((lefts, rights));
        self.recycle(&mut projected);
        out
    }
}

impl<B: ModelBackend> Runtime<B> {
    /// The draft input operation `index` of every row in one `draft_inputs`
    /// call, leaving each row's input streams in `bundle` and its kept trunk
    /// streams back in the pool. Rows the step cannot take together (a row
    /// without kept streams) stay with `qwen4_row_op`.
    pub(super) fn qwen4_rows_draft_input(
        &mut self,
        index: usize,
        shared: &Shared<'_>,
        scratch: &mut Scratch<B::Allocation>,
        rows: &mut [Row<B::Allocation>],
    ) -> Result<(), RuntimeError> {
        if rows
            .iter()
            .any(|row| row.kept.is_none() || row.bundle.is_some())
        {
            return Ok(());
        }
        let operations = shared.operations;
        let group = need(operations[index].required_weight_groups().next())?;
        let embedding = need(
            operations
                .iter()
                .find(|operation| matches!(operation.kind(), OperationKind::Embedding))
                .and_then(|operation| operation.required_weight_groups().next()),
        )?;
        let mut bytes = Vec::with_capacity(rows.len());
        let mut geometry = None;
        for row in rows.iter_mut() {
            let (b, hidden, dtype) = match row.embedding_read.take() {
                Some(pending) => step!(self.embedding_wait(pending)),
                None => step!(self.qwen4_embedding_row(embedding, row.token)),
            };
            if geometry.is_some_and(|g| g != (hidden, dtype)) {
                return Err(RuntimeError::ForwardContract);
            }
            geometry = Some((hidden, dtype));
            row.hidden = hidden;
            bytes.push(b);
        }
        let (hidden, dtype) = need(geometry)?;
        let Some(norms) = self.draft.as_ref() else {
            return Err(RuntimeError::ForwardContract);
        };
        let mut k = Kernels::<B> {
            plan: &self.plan,
            store: &self.weights.device_store,
            memory: &mut self.device_memory,
            pool: &mut *scratch,
            op: index,
            precision: shared.precision,
            prompt_chunk: self.prompt_chunk,
        };
        let kept: Vec<&B::Allocation> = rows.iter().filter_map(|row| row.kept.as_ref()).collect();
        let row_bytes: Vec<&[u8]> = bytes.iter().map(Vec::as_slice).collect();
        let outs = step!(k.draft_inputs(group, norms, &kept, &row_bytes, hidden, dtype));
        for (row, out) in rows.iter_mut().zip(outs) {
            if let Some(trunk) = row.kept.take() {
                k.put(trunk);
            }
            row.bundle = Some(out);
        }
        Ok(())
    }
}

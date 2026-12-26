use atlas_backend::{DeviceAllocation, DeviceAllocationView, ModelBackend};
use atlas_core::{
    ExecutionContext, ExecutionTraceId, NgramEmbeddingPlan, OperationKind, TokenPosition,
    WeightGroupId,
};

use super::kernels::{Kernels, Site, bk, step, undo, undo_bk, view, view_mut};
use super::lifecycle::need;
use super::row::{Lane, Row, Shared};
use super::row_buffers::NGRAM_CHUNK_ROWS;
use super::state::{LayerState, Scratch};
use crate::{Runtime, RuntimeError, TokenExecution};

impl<B: ModelBackend> Runtime<B> {
    /// The n-gram embedding of operation `index` for several rows at once, either
    /// one of each of several streams or each stream's consecutive rows together;
    /// `qwen4_row_op` then finds the rows' reads taken. Any other step (one row,
    /// or a split walk, which copies the history after every row) is left to
    /// `qwen4_row_op`.
    pub(super) fn qwen4_rows_ngram(
        &mut self,
        index: usize,
        shared_args: &Shared<'_>,
        lanes: &mut [Lane<'_, B::Allocation>],
        scratch: &mut Scratch<B::Allocation>,
        rows: &mut [Row<B::Allocation>],
        measured: &mut TokenExecution,
    ) -> Result<(), RuntimeError> {
        let operation = &shared_args.operations[index];
        let Some(plan) = operation
            .ngram_embedding()
            .filter(|_| matches!(operation.kind(), OperationKind::NgramEmbedding { .. }))
        else {
            return Ok(());
        };
        let one_each = rows.windows(2).all(|pair| pair[0].stream < pair[1].stream);
        let whole = rows.iter().all(|row| {
            lanes
                .get(row.stream)
                .is_some_and(|lane| lane.split.is_none())
        });
        let ready = rows.len() > 1
            && (one_each || whole)
            && rows.iter().all(|row| {
                row.bundle.is_some() && matches!(row.ngram_reads.get(index), Some(Some(_)))
            });
        if !ready {
            return Ok(());
        }
        let first = need(rows.first())?;
        let execution = ExecutionContext::new(
            ExecutionTraceId::new(0),
            first.token,
            TokenPosition::new(first.current),
        );
        for required in operation.required_weight_groups() {
            step!(self.qwen4_ensure(required, index, execution, measured));
        }
        let group = need(operation.required_weight_groups().next())?;
        // A stream's rows go a slice at a time, so that only a slice's embeddings
        // are held at once.
        let slices: Vec<&mut [Row<B::Allocation>]> = match one_each {
            true => vec![rows],
            false => rows
                .chunk_by_mut(|a, b| a.stream == b.stream)
                .flat_map(|run| run.chunks_mut(NGRAM_CHUNK_ROWS))
                .collect(),
        };
        let one_stream = !one_each;
        for rows in slices {
            let mut bytes = Vec::new();
            let mut spans = Vec::with_capacity(rows.len());
            for row in rows.iter_mut() {
                let pending = need(row.ngram_reads.get_mut(index).and_then(Option::take))?;
                let widened = step!(self.ngram_rows(group, pending));
                spans.push((bytes.len() as u64, widened.len() as u64));
                bytes.extend_from_slice(&widened);
            }
            let mut histories = Vec::with_capacity(rows.len());
            let mut wanted = rows.iter().map(|row| row.stream).peekable();
            for (stream, lane) in lanes.iter_mut().enumerate() {
                if wanted.peek() != Some(&stream) {
                    continue;
                }
                while wanted.next_if_eq(&stream).is_some() {}
                match lane.layers.get_mut(index) {
                    Some(LayerState::Ngram { history, .. }) => histories.push(history),
                    _ => break,
                }
            }
            if histories.len() != if one_stream { 1 } else { rows.len() } {
                return Err(RuntimeError::ForwardContract);
            }
            let mut k = Kernels::<B> {
                plan: &self.plan,
                store: &self.weights.device_store,
                memory: &mut self.device_memory,
                pool: scratch,
                op: index,
                precision: shared_args.precision,
                prompt_chunk: self.prompt_chunk,
            };
            let width = plan.stream_features() * 4;
            let uploaded = step!(k.upload_ngram_rows(&bytes, spans.len(), width));
            let mut bundles = Vec::with_capacity(rows.len());
            for row in rows.iter() {
                match row.bundle.as_ref() {
                    Some(bundle) => bundles.push(bundle),
                    None => {
                        k.put(uploaded);
                        return Err(RuntimeError::ForwardContract);
                    }
                }
            }
            let at = (&uploaded, spans.as_slice());
            let outs = k.ngram_together(group, plan, &bundles, at, (one_stream, &mut histories));
            k.put(uploaded);
            for (row, out) in rows.iter_mut().zip(step!(outs)) {
                if let Some(spent) = row.bundle.replace(out) {
                    k.put(spent);
                }
            }
        }
        Ok(())
    }
}

impl<B: ModelBackend> Kernels<'_, B> {
    /// `ngram` of several tokens in one backend call: row `n` reads `streams[n]`
    /// and the `(offset, bytes)` span `n` of `rows`. With `one_stream` the rows
    /// are consecutive and update the one history in order, else row `n` updates
    /// `histories[n]`. Returns each row's new bundle.
    fn ngram_together(
        &mut self,
        group: WeightGroupId,
        plan: &NgramEmbeddingPlan,
        streams: &[&B::Allocation],
        (rows, spans): (&B::Allocation, &[(u64, u64)]),
        (one_stream, histories): (bool, &mut [&mut B::Allocation]),
    ) -> Result<Vec<B::Allocation>, RuntimeError> {
        let (weights, geometry) = step!(self.ngram_weights(group, plan));
        let features = plan.stream_features();
        let mut embeddings = Vec::with_capacity(streams.len());
        let taken = (0..streams.len()).try_for_each(|_| {
            embeddings.push(self.take(Site::Stream, features * 4)?);
            Ok(())
        });
        let run = taken.and_then(|()| {
            let mut sources = Vec::with_capacity(streams.len());
            for bundle in streams {
                sources.push(view(Site::Stream, self.op, *bundle)?);
            }
            let mut inputs = Vec::with_capacity(spans.len());
            for &(offset, len) in spans {
                inputs.push(bk!(
                    self,
                    Site::Stream,
                    DeviceAllocationView::new(rows, offset, len)
                ));
            }
            let mut states = Vec::with_capacity(histories.len());
            for history in histories.iter_mut() {
                states.push(view_mut(Site::Stream, self.op, &mut **history)?);
            }
            let mut outs = Vec::with_capacity(embeddings.len());
            for embedding in &mut embeddings {
                outs.push(view_mut(Site::Stream, self.op, embedding)?);
            }
            match states.pop() {
                Some(history) if one_stream => bk!(
                    self,
                    Site::Stream,
                    self.memory.execute_ngram_embedding_chunk(
                        &sources, &inputs, &weights, geometry, history, &mut outs,
                    )
                ),
                last => {
                    states.extend(last);
                    bk!(
                        self,
                        Site::Stream,
                        self.memory.execute_ngram_embedding_rows(
                            &sources,
                            &inputs,
                            &weights,
                            geometry,
                            &mut states,
                            &mut outs,
                        )
                    )
                }
            }
            Ok(())
        });
        if let Err(error) = run {
            self.recycle(&mut embeddings);
            return Err(error);
        }
        let mut added = Vec::with_capacity(streams.len());
        let mut embeddings = embeddings.into_iter();
        for bundle in streams {
            let Some(embedding) = embeddings.next() else {
                self.recycle(&mut added);
                return Err(RuntimeError::ForwardContract);
            };
            match self.ngram_add(bundle, embedding) {
                Ok(out) => added.push(out),
                Err(error) => {
                    added.extend(embeddings);
                    self.recycle(&mut added);
                    return Err(error);
                }
            }
        }
        Ok(added)
    }

    /// `streams + embedding` as a rounded add into a new bundle; `embedding`
    /// goes back to the pool.
    pub(super) fn ngram_add(
        &mut self,
        streams: &B::Allocation,
        embedding: B::Allocation,
    ) -> Result<B::Allocation, RuntimeError> {
        let features = embedding.byte_len() / 4;
        let mut held = vec![embedding];
        let mut out = undo!(self, held, self.take(Site::Stream, features * 4));
        let sv = undo!(self, held + out, view(Site::Stream, self.op, streams));
        let ev = undo!(self, held + out, view(Site::Stream, self.op, &held[0]));
        let ov = undo!(self, held + out, view_mut(Site::Stream, self.op, &mut out));
        undo_bk!(
            self,
            held + out,
            Site::Stream,
            self.memory
                .execute_rounded_add(sv, ev, features, self.precision, ov)
        );
        self.recycle(&mut held);
        Ok(out)
    }
}

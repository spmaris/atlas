use atlas_backend::{
    ModelBackend, NgramEmbeddingGeometry, NgramEmbeddingWeights, NgramHashTables, ngram_row_indices,
};
use std::sync::mpsc::Receiver;

use atlas_core::{
    NgramEmbeddingPlan, Operation, OperationKind, TensorId, TensorRole, TokenId, WeightGroupId,
};

use super::kernels::{Kernels, Site, bk, step, undo, undo_bk, view, view_mut};
use super::state::LayerState;
use crate::runtime::payload_readers::{PayloadRead, ReadJob};
use crate::{Runtime, RuntimeError};

impl<B: ModelBackend> Kernels<'_, B> {
    /// Adds the n-gram embedding of the token to every stream: the kernel
    /// result is a rounded add to `streams`, returned as a new bundle.
    pub(super) fn ngram(
        &mut self,
        group: WeightGroupId,
        plan: &NgramEmbeddingPlan,
        streams: &B::Allocation,
        rows: &B::Allocation,
        history: &mut B::Allocation,
    ) -> Result<B::Allocation, RuntimeError> {
        let key = step!(self.weight(group, TensorRole::NgramKeyProjectionWeight));
        let value = step!(self.weight(group, TensorRole::NgramValueProjectionWeight));
        let norm_key = step!(self.weight(group, TensorRole::NgramKeyNormalization));
        let norm_query = step!(self.weight(group, TensorRole::NgramQueryNormalization));
        let norm_conv = step!(self.weight(group, TensorRole::NgramConvNormalization));
        let conv = step!(self.weight(group, TensorRole::NgramConvWeight));
        let geometry = bk!(
            self,
            Site::Stream,
            NgramEmbeddingGeometry::new(
                u64::from(plan.streams()),
                plan.hidden_size(),
                plan.embed_dim(),
                u64::from(plan.conv_kernel()),
                u64::from(plan.dilation()),
                plan.epsilon(),
                self.precision,
                key.dtype,
            )
        );
        let features = plan.stream_features();
        let mut embedding = step!(self.take(Site::Stream, features * 4));
        let mut held = Vec::new();
        let weights = NgramEmbeddingWeights {
            key: key.view,
            value: value.view,
            norm_key: norm_key.view,
            norm_query: norm_query.view,
            norm_conv: norm_conv.view,
            conv: conv.view,
        };
        let sv = undo!(self, held + embedding, view(Site::Stream, self.op, streams));
        let rv = undo!(self, held + embedding, view(Site::Stream, self.op, rows));
        let hv = undo!(
            self,
            held + embedding,
            view_mut(Site::Stream, self.op, history)
        );
        let ov = undo!(
            self,
            held + embedding,
            view_mut(Site::Stream, self.op, &mut embedding)
        );
        undo_bk!(
            self,
            held + embedding,
            Site::Stream,
            self.memory
                .execute_ngram_embedding(sv, rv, weights, geometry, hv, ov)
        );
        let mut out = undo!(
            self,
            held + embedding,
            self.take(Site::Stream, features * 4)
        );
        let sv = undo!(
            self,
            held + embedding + out,
            view(Site::Stream, self.op, streams)
        );
        let ev = undo!(
            self,
            held + embedding + out,
            view(Site::Stream, self.op, &embedding)
        );
        let ov = undo!(
            self,
            held + embedding + out,
            view_mut(Site::Stream, self.op, &mut out)
        );
        undo_bk!(
            self,
            held + embedding + out,
            Site::Stream,
            self.memory
                .execute_rounded_add(sv, ev, features, self.precision, ov)
        );
        self.put(embedding);
        Ok(out)
    }
}

pub(super) struct PendingNgramRows {
    reads: Reads,
    tensors: Vec<TensorId>,
}

enum Reads {
    Queued(Receiver<(usize, PayloadRead)>),
    Serial(Vec<ReadJob>),
}

impl<B: ModelBackend> Runtime<B> {
    pub(super) fn start_ngram_reads(
        &mut self,
        operations: &[Operation],
        layers: &mut [LayerState<B::Allocation>],
        token: TokenId,
    ) -> Result<Vec<Option<PendingNgramRows>>, RuntimeError> {
        let mut pending = Vec::new();
        for (index, operation) in operations.iter().enumerate() {
            let (OperationKind::NgramEmbedding { .. }, Some(plan), Some(layer)) = (
                operation.kind(),
                operation.ngram_embedding(),
                layers.get_mut(index),
            ) else {
                pending.push(None);
                continue;
            };
            let LayerState::Ngram { ids, .. } = layer else {
                return Err(RuntimeError::ForwardContract);
            };
            ids.push(token.value() as u32);
            let started = self.start_ngram_rows(index, plan, layer)?;
            pending.push(Some(started));
        }
        Ok(pending)
    }

    fn start_ngram_rows(
        &mut self,
        operation: usize,
        plan: &NgramEmbeddingPlan,
        layer: &LayerState<B::Allocation>,
    ) -> Result<PendingNgramRows, RuntimeError> {
        let LayerState::Ngram {
            ids,
            multipliers,
            head_sizes,
            head_offsets,
            ..
        } = layer
        else {
            return Err(RuntimeError::ForwardContract);
        };
        let tables = NgramHashTables {
            multipliers,
            head_sizes,
            head_offsets,
            ngram_size: plan.ngram_size() as usize,
            eos_token: plan.eos_token(),
        };
        let rows = match ngram_row_indices(tables, ids) {
            Ok(value) => value,
            Err(error) => return Err(Site::Stream.err(operation, error)),
        };
        let row_bytes = plan.row_width() * 2;
        let mut jobs = Vec::new();
        let mut tensors = Vec::new();
        for row in rows {
            let shard = (row / plan.shard_rows()) as usize;
            let Some(&tensor) = plan.tables().get(shard) else {
                return Err(RuntimeError::ForwardContract);
            };
            let Some(spec) = self.plan.tensor(tensor) else {
                return Err(RuntimeError::ForwardContract);
            };
            jobs.push(ReadJob {
                name: spec.name().to_owned(),
                tensor_byte_len: spec.shape().iter().product::<u64>() * 2,
                byte_offset: (row % plan.shard_rows()) * row_bytes,
                byte_len: row_bytes,
                shape: vec![1, plan.row_width()],
                buffer: None,
            });
            tensors.push(tensor);
        }
        let reads = match self.payloads.readers.submit(jobs) {
            Ok(receiver) => Reads::Queued(receiver),
            Err(jobs) => Reads::Serial(jobs),
        };
        Ok(PendingNgramRows { reads, tensors })
    }

    /// Rows as F32 little-endian bytes (widened from bf16), concatenated in head order.
    pub(super) fn ngram_rows(
        &self,
        group: WeightGroupId,
        pending: PendingNgramRows,
    ) -> Result<Vec<u8>, RuntimeError> {
        let PendingNgramRows { reads, tensors } = pending;
        let checkpoint_error = |index: usize, source| match tensors.get(index) {
            Some(&tensor) => RuntimeError::Checkpoint {
                group,
                tensor,
                source,
            },
            None => RuntimeError::ForwardContract,
        };
        let mut rows: Vec<Vec<u8>> = vec![Vec::new(); tensors.len()];
        match reads {
            Reads::Queued(receiver) => {
                let mut seen = vec![false; tensors.len()];
                for _ in 0..tensors.len() {
                    let Ok((index, read)) = receiver.recv() else {
                        return Err(RuntimeError::ForwardContract);
                    };
                    let (Some(slot), Some(done)) = (rows.get_mut(index), seen.get_mut(index))
                    else {
                        return Err(RuntimeError::ForwardContract);
                    };
                    match read {
                        Ok((payload, _)) => *slot = payload.bytes().to_vec(),
                        Err(source) => return Err(checkpoint_error(index, source)),
                    }
                    *done = true;
                }
                if seen.contains(&false) {
                    return Err(RuntimeError::ForwardContract);
                }
            }
            Reads::Serial(jobs) => {
                for (index, job) in jobs.iter().enumerate() {
                    let read = self.payloads.checkpoint.read_tensor_range_exact(
                        &job.name,
                        job.tensor_byte_len,
                        job.byte_offset,
                        job.byte_len,
                    );
                    match (rows.get_mut(index), read) {
                        (Some(slot), Ok(bytes)) => *slot = bytes,
                        (_, Err(source)) => return Err(checkpoint_error(index, source)),
                        (None, Ok(_)) => return Err(RuntimeError::ForwardContract),
                    }
                }
            }
        }
        let mut out = Vec::new();
        for bytes in rows {
            let (pairs, _) = bytes.as_chunks::<2>();
            for pair in pairs {
                let widened = u32::from(u16::from_le_bytes(*pair)) << 16;
                out.extend_from_slice(&f32::from_bits(widened).to_le_bytes());
            }
        }
        Ok(out)
    }
}

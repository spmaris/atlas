use atlas_backend::ModelBackend;
use atlas_core::{Operation, OperationKind, StoredDType, TensorId, TokenId, WeightGroupId};

use super::kernels::{Kernels, step};
use super::lifecycle::need;
use super::reads::Reads;
use super::row::{Row, Shared};
use super::state::Scratch;
use crate::runtime::payload_readers::ReadJob;
use crate::{Runtime, RuntimeError};

/// The most embedding rows of a prompt chunk that share one upload and one
/// conversion.
const EMBEDDING_BATCH_ROWS: usize = 64;

/// An embedding row read queued at the start of the step, with what the
/// embedding operation needs from the table.
pub(super) struct PendingEmbedding {
    pub(super) reads: Reads,
    group: WeightGroupId,
    token: TokenId,
    tensor: TensorId,
    hidden: u64,
    dtype: StoredDType,
}

impl<B: ModelBackend> Runtime<B> {
    /// The read of the embedding row of `token` and the table geometry.
    pub(super) fn embedding_job(
        &self,
        group: WeightGroupId,
        token: TokenId,
    ) -> Result<(ReadJob, TensorId, u64, StoredDType), RuntimeError> {
        let expected = need(self.weights.expected_groups.get(&group))?;
        let tensor = need(expected.tensors.first())?;
        let (vocabulary, hidden) = match tensor.shape.as_slice() {
            [vocabulary, hidden] => (*vocabulary, *hidden),
            _ => return Err(RuntimeError::ForwardContract),
        };
        if token.value() >= vocabulary {
            return Err(RuntimeError::EmbeddingTokenOutOfBounds { token, vocabulary });
        }
        let row_bytes = tensor.byte_len / vocabulary;
        let job = ReadJob {
            name: tensor.logical_name.clone(),
            tensor_byte_len: tensor.tensor_byte_len,
            byte_offset: tensor.byte_offset + token.value() * row_bytes,
            byte_len: row_bytes,
            shape: vec![1, hidden],
            buffer: None,
            companion: None,
        };
        Ok((job, tensor.id, hidden, tensor.stored_dtype))
    }

    /// The checkpoint bytes of the embedding row of `token` and the table
    /// geometry `(row bytes, hidden, vocabulary, dtype)`.
    pub(super) fn qwen4_embedding_row(
        &self,
        group: WeightGroupId,
        token: TokenId,
    ) -> Result<(Vec<u8>, u64, StoredDType), RuntimeError> {
        let (job, tensor, hidden, dtype) = self.embedding_job(group, token)?;
        if let Some(row) = self.payloads.embedding_rows.get(tensor, token.value()) {
            return Ok((row, hidden, dtype));
        }
        match self.payloads.checkpoint.read_tensor_range_exact(
            &job.name,
            job.tensor_byte_len,
            job.byte_offset,
            job.byte_len,
        ) {
            Ok(row) => {
                self.payloads
                    .embedding_rows
                    .insert(tensor, token.value(), &row);
                Ok((row, hidden, dtype))
            }
            Err(source) => Err(RuntimeError::Checkpoint {
                group,
                tensor,
                source,
            }),
        }
    }

    /// Queues the embedding row read of `token`; `None` when the row cannot be
    /// described, which the synchronous read then reports.
    pub(super) fn start_embedding_read(
        &mut self,
        operations: &[Operation],
        token: TokenId,
    ) -> Option<PendingEmbedding> {
        let group = operations
            .iter()
            .find(|operation| matches!(operation.kind(), OperationKind::Embedding))?
            .required_weight_groups()
            .next()?;
        let (job, tensor, hidden, dtype) = self.embedding_job(group, token).ok()?;
        let reads = match self.payloads.embedding_rows.get(tensor, token.value()) {
            Some(row) => Reads::Ready(vec![row]),
            None => self
                .payloads
                .reads
                .start(&mut self.payloads.readers, vec![job]),
        };
        Some(PendingEmbedding {
            reads,
            group,
            token,
            tensor,
            hidden,
            dtype,
        })
    }

    /// The embedding row bytes, hidden size and dtype of a queued read.
    pub(super) fn embedding_wait(
        &self,
        pending: PendingEmbedding,
    ) -> Result<(Vec<u8>, u64, StoredDType), RuntimeError> {
        let PendingEmbedding {
            reads,
            group,
            token,
            tensor,
            hidden,
            dtype,
        } = pending;
        let mut rows = reads.wait(&self.payloads.checkpoint, 1, |_, source| {
            RuntimeError::Checkpoint {
                group,
                tensor,
                source,
            }
        })?;
        let row = need(rows.pop())?;
        self.payloads
            .embedding_rows
            .insert(tensor, token.value(), &row);
        Ok((row, hidden, dtype))
    }

    /// The embedding operation of a prompt chunk, `EMBEDDING_BATCH_ROWS` rows
    /// at a time: a batch is uploaded and converted as soon as its own reads
    /// are done, while the later rows' reads are still in flight. Every row it
    /// embeds is left with its `bundle`; other operations are left alone.
    pub(super) fn qwen4_rows_embed(
        &mut self,
        index: usize,
        shared: &Shared<'_>,
        scratch: &mut Scratch<B::Allocation>,
        rows: &mut [Row<B::Allocation>],
    ) -> Result<(), RuntimeError> {
        let operation = &shared.operations[index];
        if !matches!(operation.kind(), OperationKind::Embedding) {
            return Ok(());
        }
        let group = need(operation.required_weight_groups().next())?;
        let mut joined = std::mem::take(&mut scratch.embedding_batch);
        let mut result = Ok(());
        for batch in rows.chunks_mut(EMBEDDING_BATCH_ROWS) {
            result = self.qwen4_embed_batch((index, group), shared, scratch, batch, &mut joined);
            if result.is_err() {
                break;
            }
        }
        scratch.embedding_batch = joined;
        result
    }

    fn qwen4_embed_batch(
        &mut self,
        (index, group): (usize, WeightGroupId),
        shared: &Shared<'_>,
        scratch: &mut Scratch<B::Allocation>,
        rows: &mut [Row<B::Allocation>],
        joined: &mut Vec<u8>,
    ) -> Result<(), RuntimeError> {
        joined.clear();
        let mut geometry = None;
        for row in rows.iter_mut() {
            let (bytes, hidden, dtype) = match row.embedding_read.take() {
                Some(pending) => step!(self.embedding_wait(pending)),
                None => step!(self.qwen4_embedding_row(group, row.token)),
            };
            joined.extend_from_slice(&bytes);
            row.hidden = hidden;
            geometry = Some((hidden, dtype));
        }
        let (hidden, dtype) = need(geometry)?;
        let mut k = Kernels::<B> {
            plan: &self.plan,
            store: &self.weights.device_store,
            memory: &mut self.device_memory,
            pool: scratch,
            op: index,
            precision: shared.precision,
            prompt_chunk: self.prompt_chunk,
        };
        let size = (rows.len(), EMBEDDING_BATCH_ROWS);
        let streams = u64::from(shared.streams);
        let bundles = step!(k.embed_rows(joined, size, hidden, streams, dtype));
        for (row, bundle) in rows.iter_mut().zip(bundles) {
            row.bundle = Some(bundle);
        }
        Ok(())
    }
}

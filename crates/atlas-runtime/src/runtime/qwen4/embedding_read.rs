use atlas_backend::ModelBackend;
use atlas_core::{Operation, OperationKind, StoredDType, TensorId, TokenId, WeightGroupId};

use super::lifecycle::need;
use super::reads::Reads;
use crate::runtime::payload_readers::ReadJob;
use crate::{Runtime, RuntimeError};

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
}

use super::embedding_validation::{embedding_group, embedding_plan_tensor};
use super::*;

pub(super) fn stored_row_bytes(tensor: &ExpectedWeightTensor) -> Result<u64, RuntimeError> {
    let element_bytes = match tensor.stored_dtype {
        StoredDType::F32 => 4_u64,
        StoredDType::Bf16 => 2_u64,
        actual => {
            return Err(RuntimeError::EmbeddingTensorDType {
                tensor: tensor.id,
                actual,
            });
        }
    };
    match tensor
        .shape
        .get(1)
        .and_then(|hidden| hidden.checked_mul(element_bytes))
    {
        Some(value) => Ok(value),
        None => Err(RuntimeError::EmbeddingByteOverflow { tensor: tensor.id }),
    }
}

impl<B: DeviceMemoryBackend> Runtime<B> {
    pub(super) fn reads_checkpoint_row(&self, operation_index: usize) -> bool {
        self.embedding.source == EmbeddingSource::CheckpointRow
            && self
                .plan
                .operations()
                .get(operation_index)
                .is_some_and(|operation| operation.kind() == &OperationKind::Embedding)
    }

    /// Reads the token's row from the checkpoint and uploads it to the row
    /// buffer, allocating the buffer on first use. The input, group and token
    /// are validated first, so an out-of-vocabulary token is refused before
    /// any read.
    ///
    /// The upload overwrites the buffer the previous token's lookup read, so
    /// every deferred launch is waited for first, exactly as before staging
    /// device weights. That wait is a no-op unless a token window holds
    /// something deferred, which the start of a token has already flushed.
    pub(super) fn load_embedding_row(
        &mut self,
        operation_index: usize,
        input: OperationInput,
    ) -> Result<(), RuntimeError> {
        let operation = match self.plan.operations().get(operation_index) {
            Some(value) => value,
            None => return Err(RuntimeError::ForwardContract),
        };
        let token = input.execution().token_id();
        let group = match embedding_group(operation, operation_index, input) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let (name, table_bytes, table_offset, tensor_id, row_bytes) = match embedding_plan_tensor(
            &self.weights.expected_groups,
            operation_index,
            token,
            group,
        ) {
            Ok((_, tensor)) => match stored_row_bytes(tensor) {
                Ok(row_bytes) => (
                    tensor.logical_name.clone(),
                    tensor.tensor_byte_len,
                    tensor.byte_offset,
                    tensor.id,
                    row_bytes,
                ),
                Err(error) => return Err(error),
            },
            Err(error) => return Err(error),
        };
        // `embedding_plan_tensor` checked `token < vocabulary`, and the table
        // length equals `vocabulary * row_bytes`, so this cannot overflow.
        let offset = table_offset.saturating_add(token.value().saturating_mul(row_bytes));
        let bytes = match self.payloads.checkpoint.read_tensor_range_exact(
            &name,
            table_bytes,
            offset,
            row_bytes,
        ) {
            Ok(value) => value,
            Err(source) => {
                return Err(RuntimeError::Checkpoint {
                    group,
                    tensor: tensor_id,
                    source,
                });
            }
        };
        match self.flush_before_staging(operation_index) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        if self.embedding.row.is_none() {
            match self.device_memory.allocate_device_bytes(row_bytes) {
                Ok(allocation) => self.embedding.row = Some(allocation),
                Err(source) => {
                    return Err(RuntimeError::DeviceAllocation {
                        group,
                        tensor: tensor_id,
                        source,
                    });
                }
            }
        }
        let allocation = match self.embedding.row.as_mut() {
            Some(value) => value,
            None => return Err(RuntimeError::ForwardContract),
        };
        match self
            .device_memory
            .populate_device_allocation_from_host(allocation, 0, &bytes)
        {
            Ok(()) => Ok(()),
            Err(source) => Err(RuntimeError::DeviceTransfer {
                group,
                tensor: tensor_id,
                source,
            }),
        }
    }
}

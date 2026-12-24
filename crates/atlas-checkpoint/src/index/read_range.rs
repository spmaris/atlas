use crate::{
    CheckpointError,
    gguf::SourceEncoding,
    payload_buffer::{PayloadReadTiming, obtain_payload_buffer, payload_length_to_usize},
    payload_read::{PayloadSpan, ShardFiles, read_payload_into},
};

use super::{CheckpointIndex, PayloadRangeRequest, payload_range_length};

impl CheckpointIndex {
    /// whole tensor, checked as `read_tensor_payload_exact` checks it. The
    /// bytes are those of the same range of a whole-tensor read, through the
    /// same direct or buffered read path. A range that overflows or ends past
    /// the tensor is refused before any read.
    pub fn read_tensor_range_exact(
        &self,
        logical_name: &str,
        expected_byte_len: u64,
        offset: u64,
        length: u64,
    ) -> Result<Vec<u8>, CheckpointError> {
        let indexed = match self.tensors_by_name.get(logical_name) {
            Some(value) => value,
            None => {
                return Err(CheckpointError::UnknownTensor {
                    tensor: logical_name.to_owned(),
                });
            }
        };
        if indexed.encoding != SourceEncoding::Plain {
            let range = PayloadRangeRequest {
                offset,
                length,
                shape: &[length],
            };
            return match self.read_encoded_into(indexed, expected_byte_len, Some(range), None) {
                Ok((payload, _)) => Ok(payload.bytes().to_vec()),
                Err(error) => Err(error),
            };
        }
        let absolute_range = indexed.location.absolute_range.clone();
        let indexed_byte_len = match payload_range_length(logical_name, &absolute_range) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        if expected_byte_len != indexed_byte_len {
            return Err(CheckpointError::PayloadLengthMismatch {
                tensor: logical_name.to_owned(),
                requested: expected_byte_len,
                indexed: indexed_byte_len,
            });
        }
        match offset.checked_add(length) {
            Some(end) if end <= indexed_byte_len => {}
            _ => {
                return Err(CheckpointError::PayloadRangeOutOfBounds {
                    tensor: logical_name.to_owned(),
                    offset,
                    length,
                    tensor_bytes: indexed_byte_len,
                });
            }
        }
        let shard = match self
            .shards
            .iter()
            .find(|shard| shard.id == indexed.location.shard)
        {
            Some(value) => value,
            None => {
                return Err(CheckpointError::UnknownPayloadShard {
                    tensor: logical_name.to_owned(),
                    shard: indexed.location.shard,
                });
            }
        };
        let retained = match self.retained_shards.get(&indexed.location.shard) {
            Some(value) => value,
            None => {
                return Err(CheckpointError::MissingRetainedShard {
                    tensor: logical_name.to_owned(),
                    shard: indexed.location.shard,
                });
            }
        };
        // Cannot overflow: the range fits the tensor, which ends at a `u64`.
        let start = absolute_range.start + offset;
        let span = match PayloadSpan::new(logical_name, start, length) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let mut timing = PayloadReadTiming::default();
        let mut buffer =
            match obtain_payload_buffer(logical_name, length, span.window_len, None, &mut timing) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
        let files = ShardFiles {
            buffered: &retained.file,
            direct: retained.direct.as_ref(),
            path: &shard.path,
            shard: retained.id,
        };
        let data_offset =
            match read_payload_into(&files, logical_name, start, length, &span, &mut buffer) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
        let length_usize = match payload_length_to_usize(logical_name, length) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let end = data_offset.saturating_add(length_usize);
        match buffer.window().get(data_offset..end) {
            Some(bytes) => Ok(bytes.to_vec()),
            None => Err(CheckpointError::PayloadLengthConversion {
                tensor: logical_name.to_owned(),
                length,
            }),
        }
    }
}

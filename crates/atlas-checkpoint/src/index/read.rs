use std::time::Instant;

use crate::{
    CheckpointError,
    gguf::SourceEncoding,
    payload::OwnedTensorPayload,
    payload_buffer::{PayloadBuffer, PayloadReadTiming, obtain_payload_buffer},
    payload_read::{PayloadSpan, ShardFiles, read_payload_into},
};

use super::{CheckpointIndex, PayloadRangeRequest, payload_range_length};

impl CheckpointIndex {
    pub fn read_tensor_payload_exact(
        &self,
        logical_name: &str,
        expected_byte_len: u64,
    ) -> Result<OwnedTensorPayload, CheckpointError> {
        match self.read_tensor_payload_exact_timed(logical_name, expected_byte_len) {
            Ok((payload, _)) => Ok(payload),
            Err(error) => Err(error),
        }
    }

    pub fn read_tensor_payload_exact_timed(
        &self,
        logical_name: &str,
        expected_byte_len: u64,
    ) -> Result<(OwnedTensorPayload, PayloadReadTiming), CheckpointError> {
        self.read_tensor_payload_exact_into(logical_name, expected_byte_len, None)
    }

    /// `read_tensor_payload_exact_timed` that fills `recycled`, a buffer taken
    /// from an earlier payload with `OwnedTensorPayload::into_buffer`, instead
    /// of allocating when its window is large enough (otherwise it is dropped
    /// and a fresh buffer is allocated). A recycled buffer is not zero-filled
    /// again; every returned byte is overwritten by the read. Identical bytes
    /// and errors; the buffer is not returned on error.
    pub fn read_tensor_payload_exact_into(
        &self,
        logical_name: &str,
        expected_byte_len: u64,
        recycled: Option<PayloadBuffer>,
    ) -> Result<(OwnedTensorPayload, PayloadReadTiming), CheckpointError> {
        self.read_payload_window_into(logical_name, expected_byte_len, None, recycled)
    }

    /// `read_tensor_payload_exact_into` for `length` bytes at `offset` within
    /// the tensor (`expected_byte_len` is still the whole tensor, checked as
    /// there). The payload carries `shape` and the range's own absolute range;
    /// its bytes equal that range of a whole-tensor read. The buffer needs no
    /// more room than a whole-tensor buffer of `length` bytes: the aligned
    /// superset read of any range fits its spare page. A range that overflows
    /// or ends past the tensor is refused before any read.
    pub fn read_tensor_payload_range_into(
        &self,
        logical_name: &str,
        expected_byte_len: u64,
        range: PayloadRangeRequest<'_>,
        recycled: Option<PayloadBuffer>,
    ) -> Result<(OwnedTensorPayload, PayloadReadTiming), CheckpointError> {
        self.read_payload_window_into(logical_name, expected_byte_len, Some(range), recycled)
    }

    fn read_payload_window_into(
        &self,
        logical_name: &str,
        expected_byte_len: u64,
        window: Option<PayloadRangeRequest<'_>>,
        recycled: Option<PayloadBuffer>,
    ) -> Result<(OwnedTensorPayload, PayloadReadTiming), CheckpointError> {
        let mut timing = PayloadReadTiming::default();
        let indexed = match self.tensors_by_name.get(logical_name) {
            Some(value) => value,
            None => {
                return Err(CheckpointError::UnknownTensor {
                    tensor: logical_name.to_owned(),
                });
            }
        };
        if indexed.encoding != SourceEncoding::Plain {
            return self.read_encoded_into(indexed, expected_byte_len, window, recycled);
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
        let (absolute_range, shape, indexed_byte_len) = match window {
            None => (absolute_range, indexed.shape.clone(), indexed_byte_len),
            Some(request) => {
                match request.offset.checked_add(request.length) {
                    Some(end) if end <= indexed_byte_len => {}
                    _ => {
                        return Err(CheckpointError::PayloadRangeOutOfBounds {
                            tensor: logical_name.to_owned(),
                            offset: request.offset,
                            length: request.length,
                            tensor_bytes: indexed_byte_len,
                        });
                    }
                }
                // Cannot overflow: the range fits the tensor, which ends at a `u64`.
                let start = absolute_range.start + request.offset;
                (
                    start..start + request.length,
                    request.shape.to_vec(),
                    request.length,
                )
            }
        };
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
        let span = match PayloadSpan::new(logical_name, absolute_range.start, indexed_byte_len) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let mut buffer = match obtain_payload_buffer(
            logical_name,
            indexed_byte_len,
            span.window_len,
            recycled,
            &mut timing,
        ) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        tracing::trace!(
            tensor = logical_name,
            retained_shard_id = retained.id.value(),
            offset = absolute_range.start,
            requested_bytes = indexed_byte_len,
            "starting exact checkpoint tensor payload read"
        );
        let files = ShardFiles {
            buffered: &retained.file,
            direct: retained.direct.as_ref(),
            path: &shard.path,
            shard: retained.id,
        };
        let read_started = Instant::now();
        let read_result = read_payload_into(
            &files,
            logical_name,
            absolute_range.start,
            indexed_byte_len,
            &span,
            &mut buffer,
        );
        timing.read_nanoseconds = read_started.elapsed().as_nanos();
        let data_offset = match read_result {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        tracing::trace!(
            tensor = logical_name,
            retained_shard_id = retained.id.value(),
            requested_bytes = indexed_byte_len,
            payload_read_bytes = indexed_byte_len,
            "completed exact checkpoint tensor payload read"
        );
        let payload = OwnedTensorPayload::new(
            logical_name.to_owned(),
            shard.id,
            absolute_range,
            indexed.dtype,
            shape,
            buffer,
            data_offset..data_offset + indexed_byte_len as usize,
        );
        Ok((payload, timing))
    }
}

use std::ops::Range;

use atlas_core::StoredDType;

use crate::{ShardId, payload_buffer::PayloadBuffer};

/// The buffer is larger than the tensor (page padding for direct reads), so
/// the tensor bytes are the `data_range` slice of its window. Byte accounting
/// elsewhere stays on the logical tensor length, [`Self::byte_len`].
pub struct OwnedTensorPayload {
    logical_name: String,
    shard_id: ShardId,
    absolute_range: Range<u64>,
    stored_dtype: StoredDType,
    shape: Vec<u64>,
    buffer: PayloadBuffer,
    data_range: Range<usize>,
}

impl OwnedTensorPayload {
    pub(crate) fn new(
        logical_name: String,
        shard_id: ShardId,
        absolute_range: Range<u64>,
        stored_dtype: StoredDType,
        shape: Vec<u64>,
        buffer: PayloadBuffer,
        data_range: Range<usize>,
    ) -> Self {
        Self {
            logical_name,
            shard_id,
            absolute_range,
            stored_dtype,
            shape,
            buffer,
            data_range,
        }
    }

    #[must_use]
    pub fn logical_name(&self) -> &str {
        &self.logical_name
    }

    #[must_use]
    pub const fn shard_id(&self) -> ShardId {
        self.shard_id
    }

    /// The stored bytes the payload was read from.
    #[must_use]
    pub const fn absolute_range(&self) -> &Range<u64> {
        &self.absolute_range
    }

    #[must_use]
    pub const fn stored_dtype(&self) -> StoredDType {
        self.stored_dtype
    }

    #[must_use]
    pub fn shape(&self) -> &[u64] {
        &self.shape
    }

    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        match self.buffer.window().get(self.data_range.clone()) {
            Some(value) => value,
            None => &[],
        }
    }

    #[must_use]
    pub const fn byte_len(&self) -> u64 {
        (self.data_range.end - self.data_range.start) as u64
    }

    #[must_use]
    pub fn into_buffer(self) -> PayloadBuffer {
        self.buffer
    }
}

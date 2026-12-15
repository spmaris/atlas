use super::*;

pub(super) struct PayloadSource {
    pub(super) checkpoint: Arc<CheckpointIndex>,
    pub(super) prefetch: payload_prefetch::PayloadPrefetch,
    pub(super) readers: payload_readers::PayloadReaders,
    pub(super) pool: payload_buffer_pool::PayloadBufferPool,
    pub(super) reads: qwen4::ReadStore,
    pub(super) embedding_rows: embedding_rows::EmbeddingRowCache,
}

impl PayloadSource {
    pub(super) fn pool_bytes(&self) -> usize {
        self.pool.bytes()
    }

    pub(super) fn buffers_recycled(&self) -> u64 {
        self.pool.recycled()
    }

    pub(super) fn reader_threads(&self) -> usize {
        self.readers.thread_count()
    }

    pub(super) fn indexed_tensor(&self, logical_name: &str) -> Option<&IndexedTensor> {
        self.checkpoint.tensor_by_name(logical_name)
    }
}

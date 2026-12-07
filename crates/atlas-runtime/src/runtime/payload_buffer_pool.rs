//! Bounded pool of host payload buffers recycled between weight-group loads.
//!
//! A direct checkpoint read into a freshly allocated buffer is dominated by
//! page faults, while a read into a buffer that was already touched is not
//! Host eviction therefore hands the evicted group's buffers here
//! instead of freeing them, and the next load takes them back, but only a
//! buffer whose window is exactly the size the read needs: a larger one would
//! back a small tensor and stay resident unaccounted by the host store. The pool only
//! holds memory that was already resident in the host store, and never more
//! than `PAYLOAD_POOL_CAPACITY_BYTES`; a buffer that would exceed the bound is
//! simply dropped.

use std::collections::BTreeMap;

use atlas_checkpoint::PayloadBuffer;

/// Upper bound on the bytes of buffer windows the pool retains: sixteen routed
/// expert groups of about 14 MiB each (224 MiB), enough to cover the groups one
/// token evicts and loads.
pub(super) const PAYLOAD_POOL_CAPACITY_BYTES: usize = 16 * 14 * 1024 * 1024;

pub(super) struct PayloadBufferPool {
    buffers: BTreeMap<usize, Vec<PayloadBuffer>>,
    bytes: usize,
    cap_bytes: usize,
    recycled: u64,
}

impl Default for PayloadBufferPool {
    fn default() -> Self {
        Self::with_cap(PAYLOAD_POOL_CAPACITY_BYTES)
    }
}

impl PayloadBufferPool {
    pub(super) fn with_cap(cap_bytes: usize) -> Self {
        Self {
            buffers: BTreeMap::new(),
            bytes: 0,
            cap_bytes,
            recycled: 0,
        }
    }

    pub(super) fn give(&mut self, buffer: PayloadBuffer) {
        let capacity = buffer.capacity();
        if !buffer.is_aligned() {
            return;
        }
        match self.bytes.checked_add(capacity) {
            Some(total) if total <= self.cap_bytes => self.bytes = total,
            Some(_) | None => return,
        }
        self.buffers.entry(capacity).or_default().push(buffer);
    }

    /// Removes and returns a pooled buffer whose window capacity equals
    /// `PayloadBuffer::capacity_for(byte_len)` exactly, if any. A larger
    /// buffer is never returned.
    pub(super) fn take(&mut self, byte_len: u64) -> Option<PayloadBuffer> {
        let capacity = match PayloadBuffer::capacity_for(byte_len) {
            Some(value) => value,
            None => return None,
        };
        let list = match self.buffers.get_mut(&capacity) {
            Some(value) => value,
            None => return None,
        };
        let buffer = match list.pop() {
            Some(value) => value,
            None => return None,
        };
        if list.is_empty() {
            self.buffers.remove(&capacity);
        }
        self.bytes = self.bytes.saturating_sub(capacity);
        self.recycled += 1;
        Some(buffer)
    }

    pub(super) const fn bytes(&self) -> usize {
        self.bytes
    }

    pub(super) const fn recycled(&self) -> u64 {
        self.recycled
    }
}

//! Bounded pool of host payload buffers recycled between weight-group loads.
//!
//! A direct checkpoint read into a freshly allocated buffer is dominated by
//! page faults, while a read into a buffer that was already touched is not
//! Host eviction therefore hands the evicted group's buffers here
//! instead of freeing them, and the next load takes them back, but only a
//! buffer whose window is exactly the size the read needs: a larger one would
//! back a small tensor and stay resident unaccounted by the host store. The pool only
//! holds memory that was already resident in the host store, and never more
//! than the cap its plan gives it; a buffer that would exceed the bound is
//! simply dropped.

use std::collections::BTreeMap;

use atlas_checkpoint::PayloadBuffer;
use atlas_core::ModelPlan;

/// Cap for a plan that pages its experts, 1 GiB, for which the memory budget
/// leaves room beside the host store (`PAYLOAD_BUFFER_BYTES`). It is this large
/// because experts read ahead change hands in waves: when a layer's
/// reads end, the buffers of evicted experts come back while no new read takes
/// them. Kept, they serve the next layer, so hardly any buffer is allocated
/// once the host store is full. Measured with DeepSeek V4.1 and a 48 GiB store:
/// no buffer dropped, host memory beside the store flat at 1.52 GB over 12
/// prompts of 96 tokens.
const PAGING_POOL_CAPACITY_BYTES: usize = 1 << 30;

/// Cap for every other plan, 224 MiB. The memory budget reserves nothing for
/// these buffers: what is kept comes out of the margin it leaves on the host.
const UNRESERVED_POOL_CAPACITY_BYTES: usize = 16 * 14 * 1024 * 1024;

pub(super) struct PayloadBufferPool {
    buffers: BTreeMap<usize, Vec<PayloadBuffer>>,
    bytes: usize,
    cap_bytes: usize,
    recycled: u64,
}

impl PayloadBufferPool {
    /// The pool of a runtime that executes `plan`, capped by the rule that
    /// also decides whether the memory budget reserves room for it.
    pub(super) fn for_plan(plan: &ModelPlan) -> Self {
        match plan.pages_experts() {
            true => Self::with_cap(PAGING_POOL_CAPACITY_BYTES),
            false => Self::with_cap(UNRESERVED_POOL_CAPACITY_BYTES),
        }
    }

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

    #[cfg(test)]
    pub(super) const fn cap_bytes(&self) -> usize {
        self.cap_bytes
    }

    pub(super) const fn bytes(&self) -> usize {
        self.bytes
    }

    pub(super) const fn recycled(&self) -> u64 {
        self.recycled
    }
}

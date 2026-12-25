use std::os::raw::c_void;
use std::ptr;

use super::*;
use crate::hip::ffi::{
    atlas_hip_copy_d2h_async_v1, atlas_hip_event_create_v1, atlas_hip_event_destroy_v1,
    atlas_hip_event_record_v1, atlas_hip_event_synchronize_v1, atlas_hip_host_allocate_v1,
    atlas_hip_host_release_v1, atlas_hip_synchronize_v1,
};
use atlas_backend::implementer::readback;
use atlas_backend::{AsyncF32ReadbackBackend, AsyncReadbackOperation, GreedyPick};

pub(super) fn status(operation: AsyncReadbackOperation, status: i32) -> Result<(), BackendError> {
    if status == 0 {
        return Ok(());
    }
    let (name, message) = hip_error_text(status);
    Err(BackendError::HipAsyncReadbackStatus {
        operation,
        status,
        name,
        message,
    })
}

/// Fewest bytes a pick's readback copies, though a pick is a few words. A copy that waits in the system DMA
/// engine behind a step's kernels makes those kernels run faster: 2 to 3 % of a decode step on an RX 7900 XTX.
/// HIP sends copies there from somewhere between 16 KiB (no gain measured) and 32 KiB (full gain).
pub(super) const QUEUED_COPY_BYTES: u64 = 64 << 10;

/// The pinned host buffer and event behind asynchronous readbacks. One buffer
/// serves every readback: a new `begin` first waits for the previous copy.
pub(super) struct AsyncReadbackState {
    ordinal: u32,
    host: *mut c_void,
    capacity: u64,
    event: *mut c_void,
    /// A copy was enqueued and its event has not been synchronized since.
    in_flight: bool,
    serial: u64,
}

impl AsyncReadbackState {
    pub(super) const fn new(ordinal: u32) -> Self {
        Self {
            ordinal,
            host: ptr::null_mut(),
            capacity: 0,
            event: ptr::null_mut(),
            in_flight: false,
            serial: 0,
        }
    }

    fn drain(&mut self) -> Result<(), BackendError> {
        if !self.in_flight {
            return Ok(());
        }
        // SAFETY: `event` was created by `atlas_hip_event_create_v1` and is live until drop;
        // the call takes no other pointer.
        let value = unsafe { atlas_hip_event_synchronize_v1(self.event) };
        match status(AsyncReadbackOperation::EventSynchronize, value) {
            Ok(()) => {
                self.in_flight = false;
                Ok(())
            }
            Err(error) => Err(error),
        }
    }

    fn prepare(&mut self, bytes: u64) -> Result<(), BackendError> {
        match self.drain() {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        if self.event.is_null() {
            let mut event = ptr::null_mut();
            // SAFETY: `event` is a valid out pointer for one handle.
            let value = unsafe { atlas_hip_event_create_v1(&mut event) };
            match status(AsyncReadbackOperation::EventCreate, value) {
                Ok(()) => self.event = event,
                Err(error) => return Err(error),
            }
        }
        if self.capacity >= bytes {
            return Ok(());
        }
        if !self.host.is_null() {
            // SAFETY: `host` came from `atlas_hip_host_allocate_v1` and no copy into it is in
            // flight after `drain`. It is cleared right after, so it cannot be freed twice.
            let value = unsafe { atlas_hip_host_release_v1(self.host) };
            self.host = ptr::null_mut();
            self.capacity = 0;
            match status(AsyncReadbackOperation::HostAllocate, value) {
                Ok(()) => {}
                Err(error) => return Err(error),
            }
        }
        let mut host = ptr::null_mut();
        // SAFETY: `host` is a valid out pointer for one handle.
        let value = unsafe { atlas_hip_host_allocate_v1(bytes, &mut host) };
        match status(AsyncReadbackOperation::HostAllocate, value) {
            Ok(()) => {
                self.host = host;
                self.capacity = bytes;
                Ok(())
            }
            Err(error) => Err(error),
        }
    }
    /// Enqueues a copy of `bytes` at `source + offset` into the pinned buffer, ordered after all
    /// enqueued work, and returns its serial.
    ///
    /// # Safety
    /// `source` must be a live device pointer with `bytes` readable bytes from `offset`.
    pub(super) unsafe fn enqueue(
        &mut self,
        source: *const c_void,
        offset: u64,
        bytes: u64,
    ) -> Result<u64, BackendError> {
        match self.prepare(bytes) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        // SAFETY: the caller vouches for `source`; `host` is a live pinned buffer of at least
        // `bytes`, and no earlier copy targets it after `prepare`. The buffer outlives the copy:
        // it is freed only after `drain`.
        let copied = unsafe { atlas_hip_copy_d2h_async_v1(self.host, source, offset, bytes) };
        match status(AsyncReadbackOperation::Copy, copied) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        // SAFETY: `event` is live; recording takes no other pointer.
        let recorded = unsafe { atlas_hip_event_record_v1(self.event) };
        match status(AsyncReadbackOperation::EventRecord, recorded) {
            Ok(()) => {}
            Err(e) => {
                // The copy is enqueued but has no event to wait on, so drain the device before
                // the buffer can be reused.
                // SAFETY: no arguments.
                let _ = unsafe { atlas_hip_synchronize_v1() };
                return Err(e);
            }
        }
        self.in_flight = true;
        self.serial += 1;
        Ok(self.serial)
    }

    /// Waits for the latest enqueued copy and returns its first `count` words.
    pub(super) fn read_words(&mut self, count: usize) -> Result<Vec<u32>, BackendError> {
        match self.drain() {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        // SAFETY: the latest enqueued copy completed, so `host` holds at least `count * 4` bytes
        // of it, page aligned, and nothing writes it until the next `enqueue`.
        let words = unsafe { std::slice::from_raw_parts(self.host.cast::<u32>(), count) };
        Ok(words.to_vec())
    }
}

impl Drop for AsyncReadbackState {
    fn drop(&mut self) {
        if self.host.is_null() && self.event.is_null() {
            return;
        }
        if let Err(error) = bind_device(self.ordinal) {
            tracing::error!(error = %error, "ROCm asynchronous readback buffers leaked on drop");
            return;
        }
        if let Err(error) = self.drain() {
            // The copy may still target the buffer, so freeing it would be unsound.
            tracing::error!(error = %error, "ROCm asynchronous readback buffers leaked on drop");
            return;
        }
        if !self.event.is_null() {
            // SAFETY: created by `atlas_hip_event_create_v1`, destroyed once here.
            let value = unsafe { atlas_hip_event_destroy_v1(self.event) };
            if value != 0 {
                tracing::error!(status = value, "ROCm readback event destroy failed on drop");
            }
        }
        if !self.host.is_null() {
            // SAFETY: allocated by `atlas_hip_host_allocate_v1`, no copy in flight after `drain`.
            let value = unsafe { atlas_hip_host_release_v1(self.host) };
            if value != 0 {
                tracing::error!(
                    status = value,
                    "ROCm pinned readback buffer free failed on drop"
                );
            }
        }
    }
}

pub struct RocmPendingReadback {
    serial: u64,
    count: usize,
}

impl AsyncF32ReadbackBackend for RocmDeviceMemory {
    type Pending = RocmPendingReadback;

    fn begin_read_f32(
        &mut self,
        source: DeviceAllocationView<'_, Self::Allocation>,
        count: usize,
    ) -> Result<Self::Pending, BackendError> {
        let bytes = match readback::validate(self.device.id(), &source, count) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let resource = match source.allocation().resource.as_ref() {
            Some(v) => v,
            None => {
                return Err(BackendError::AllocationAlreadyReleased {
                    device: source.device_id(),
                });
            }
        };
        match bind_device(self.ordinal) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        // SAFETY: the checked live, aligned F32 view holds `bytes` readable device bytes from
        // `offset`, and `pointer` is its allocation.
        let serial = unsafe {
            self.async_readback
                .enqueue(resource.pointer, source.offset(), bytes)
        };
        let serial = match serial {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        Ok(RocmPendingReadback { serial, count })
    }

    fn finish_read_f32(
        &mut self,
        pending: Self::Pending,
        output: &mut [f32],
    ) -> Result<(), BackendError> {
        let state = &mut self.async_readback;
        if pending.serial != state.serial || pending.count != output.len() {
            return Err(BackendError::AsyncReadbackTicket);
        }
        match bind_device(self.ordinal) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        match state.drain() {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        // SAFETY: the ticket is the latest begun readback, so `host` holds at least
        // `count * 4` bytes written by its completed copy, page aligned, and nothing else
        // writes it until the next `begin`, which needs `&mut self`.
        let values = unsafe { std::slice::from_raw_parts(state.host.cast::<f32>(), pending.count) };
        output.copy_from_slice(values);
        Ok(())
    }

    fn greedy_rows(
        &mut self,
        logits: DeviceAllocationView<'_, Self::Allocation>,
        vocabulary: usize,
        rows: usize,
    ) -> Result<Vec<(GreedyPick, f32)>, BackendError> {
        self.greedy_rows_device(logits, vocabulary, rows)
    }

    fn top1_rows(
        &mut self,
        logits: DeviceAllocationView<'_, Self::Allocation>,
        vocabulary: usize,
        rows: usize,
    ) -> Result<Vec<(GreedyPick, f32)>, BackendError> {
        self.top1_rows_device(logits, vocabulary, rows)
    }

    fn finish_read_f32_rows(
        &mut self,
        pending: Self::Pending,
        count: usize,
        row: usize,
    ) -> Result<Vec<Vec<f32>>, BackendError> {
        let state = &mut self.async_readback;
        if pending.serial != state.serial
            || pending.count != count
            || row == 0
            || !count.is_multiple_of(row)
        {
            return Err(BackendError::AsyncReadbackTicket);
        }
        match bind_device(self.ordinal) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        match state.drain() {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        // SAFETY: the ticket is the latest begun readback, so `host` holds at least
        // `count * 4` bytes written by its completed copy, page aligned, and nothing else
        // writes it until the next `begin`, which needs `&mut self`.
        let values = unsafe { std::slice::from_raw_parts(state.host.cast::<f32>(), count) };
        let mut rows = Vec::new();
        if let Err(source) = rows.try_reserve_exact(count / row) {
            return Err(BackendError::HostBufferAllocationFailed {
                byte_len: (count / row) as u64 * 24,
                source,
            });
        }
        for chunk in values.chunks(row) {
            let mut one = Vec::new();
            if let Err(source) = one.try_reserve_exact(row) {
                return Err(BackendError::HostBufferAllocationFailed {
                    byte_len: row as u64 * 4,
                    source,
                });
            }
            one.extend_from_slice(chunk);
            rows.push(one);
        }
        Ok(rows)
    }
}

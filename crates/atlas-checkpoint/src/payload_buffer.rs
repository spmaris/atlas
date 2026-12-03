use std::time::Instant;

use crate::CheckpointError;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct PayloadReadTiming {
    pub allocation_nanoseconds: u128,
    pub read_nanoseconds: u128,
}

pub(crate) fn payload_length_to_usize(
    logical_name: &str,
    length: u64,
) -> Result<usize, CheckpointError> {
    match length.try_into() {
        Ok(value) => Ok(value),
        Err(_) => Err(CheckpointError::PayloadLengthConversion {
            tensor: logical_name.to_owned(),
            length,
        }),
    }
}

/// Alignment, in bytes, of the window of a [`PayloadBuffer`]. Direct reads
/// require the memory address, file offset and length to be multiples of the
/// logical block size; a page is a multiple of every block size in use.
pub(crate) const PAYLOAD_PAGE_BYTES: usize = 4096;

/// Safe Rust cannot allocate aligned memory directly, so the buffer owns a
/// plain `Vec<u8>` over-allocated by one page and exposes the sub-slice that
/// starts at the first page boundary. The `Vec` never reallocates, so the
/// window stays aligned for the life of the buffer, including while it sits in
/// a recycling pool. If the allocator cannot supply an aligned window the
/// buffer is marked unaligned and every read into it uses buffered I/O.
pub struct PayloadBuffer {
    storage: Vec<u8>,
    window_start: usize,
    capacity: usize,
    aligned: bool,
}

impl PayloadBuffer {
    /// The window capacity a fresh buffer for a tensor of `byte_len` bytes
    /// gets: its length rounded up to whole pages plus one spare page, which
    /// holds the aligned superset read of that tensor at any file offset. The
    /// result is `None` if it does not fit in `usize`.
    #[must_use]
    pub fn capacity_for(byte_len: u64) -> Option<usize> {
        let length: usize = match byte_len.try_into() {
            Ok(value) => value,
            Err(_) => return None,
        };
        let pages = match length
            .div_ceil(PAYLOAD_PAGE_BYTES)
            .checked_mul(PAYLOAD_PAGE_BYTES)
        {
            Some(value) => value,
            None => return None,
        };
        pages.checked_add(PAYLOAD_PAGE_BYTES)
    }

    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    #[must_use]
    pub const fn is_aligned(&self) -> bool {
        self.aligned
    }

    pub(crate) fn window(&self) -> &[u8] {
        &self.storage[self.window_start..self.window_start + self.capacity]
    }

    pub(crate) fn window_mut(&mut self) -> &mut [u8] {
        &mut self.storage[self.window_start..self.window_start + self.capacity]
    }
}

pub(crate) fn allocate_payload_buffer(
    logical_name: &str,
    length: u64,
) -> Result<PayloadBuffer, CheckpointError> {
    let length_usize = match payload_length_to_usize(logical_name, length) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    // Saturating: an unrepresentable size must surface as the allocator's own
    // typed failure below rather than wrap or panic here.
    let capacity = length_usize
        .div_ceil(PAYLOAD_PAGE_BYTES)
        .saturating_mul(PAYLOAD_PAGE_BYTES)
        .saturating_add(PAYLOAD_PAGE_BYTES);
    let total = capacity.saturating_add(PAYLOAD_PAGE_BYTES);
    let mut storage = Vec::new();
    if let Err(source) = storage.try_reserve_exact(total) {
        return Err(CheckpointError::PayloadAllocation {
            tensor: logical_name.to_owned(),
            length,
            source,
        });
    }
    storage.resize(total, 0);
    let offset = storage.as_ptr().align_offset(PAYLOAD_PAGE_BYTES);
    let (window_start, aligned) = if offset < PAYLOAD_PAGE_BYTES {
        (offset, true)
    } else {
        (0, false)
    };
    Ok(PayloadBuffer {
        storage,
        window_start,
        capacity,
        aligned,
    })
}

/// Returns the buffer a payload read fills, recording the time taken in
/// `timing`. A recycled buffer is used as is, without zero-filling, when it is
/// aligned and its window holds `window_len` bytes; anything else is dropped
/// and a fresh buffer is allocated. The caller overwrites every byte of the
/// range it returns, so no stale content is ever visible.
pub(crate) fn obtain_payload_buffer(
    logical_name: &str,
    length: u64,
    window_len: usize,
    recycled: Option<PayloadBuffer>,
    timing: &mut PayloadReadTiming,
) -> Result<PayloadBuffer, CheckpointError> {
    let started = Instant::now();
    let result = match recycled {
        Some(buffer) if buffer.aligned && buffer.capacity >= window_len => Ok(buffer),
        Some(_) | None => allocate_payload_buffer(logical_name, length),
    };
    timing.allocation_nanoseconds = started.elapsed().as_nanos();
    result
}

use super::async_readback::{QUEUED_COPY_BYTES, status};
use super::*;
use crate::hip::ffi::atlas_hip_argmax_rows_v2;
use atlas_backend::implementer::readback;
use atlas_backend::{AsyncReadbackOperation, GreedyPick};

/// Words written per part of a row by the argmax kernel: non-finite flag, index, bits of that index's value.
const WORDS: usize = 3;
/// The most logits one workgroup of the kernel reduces: a whole row in one workgroup takes 32 us.
const PART: usize = 8192;

impl RocmDeviceMemory {
    /// `greedy_rows` reduced on the device; only `QUEUED_COPY_BYTES` come back for a usual step.
    pub(super) fn greedy_rows_device(
        &mut self,
        logits: DeviceAllocationView<'_, RocmAllocation>,
        vocabulary: usize,
        rows: usize,
    ) -> Result<Vec<(GreedyPick, f32)>, BackendError> {
        let count = match vocabulary.checked_mul(rows) {
            Some(v) if v > 0 => v,
            _ => return Err(BackendError::AsyncReadbackTicket),
        };
        match readback::validate(self.device.id(), &logits, count) {
            Ok(_) => {}
            Err(e) => return Err(e),
        }
        let resource = match logits.allocation().resource.as_ref() {
            Some(v) => v,
            None => {
                return Err(BackendError::AllocationAlreadyReleased {
                    device: logits.device_id(),
                });
            }
        };
        let (origin, offset) = (resource.pointer, logits.offset());
        match bind_device(self.ordinal) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let part = PART.min(vocabulary);
        let parts = vocabulary.div_ceil(part);
        let bytes = ((rows * parts * WORDS * 4) as u64).max(QUEUED_COPY_BYTES);
        let scratch = match self.scratch(bytes) {
            Ok((pointer, _)) => pointer,
            Err(e) => return Err(e),
        };
        // SAFETY: the checked live, aligned view holds `rows * vocabulary` F32 values from
        // `offset`; `scratch` holds `bytes` device bytes and is distinct from the logits.
        let launched = unsafe {
            atlas_hip_argmax_rows_v2(
                origin,
                offset,
                vocabulary as u64,
                part as u64,
                rows as u64,
                scratch,
                0,
            )
        };
        match status(AsyncReadbackOperation::Argmax, launched) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        // SAFETY: `scratch` is live with `bytes` readable bytes, written by the launch above.
        let serial = unsafe { self.async_readback.enqueue(scratch, 0, bytes) };
        match serial {
            Ok(_) => {}
            Err(e) => return Err(e),
        }
        let words = match self.async_readback.read_words(rows * parts * WORDS) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let (picks, _) = words.as_chunks::<WORDS>();
        Ok(picks.chunks(parts).map(row_pick).collect())
    }
}

/// The pick of a row from the picks of its parts in rising order: the first non-finite value, else the first of the
/// largest values.
fn row_pick(parts: &[[u32; WORDS]]) -> (GreedyPick, f32) {
    let mut best = (GreedyPick::Token(0), f32::NEG_INFINITY);
    for &[flag, index, bits] in parts {
        if flag != 0 {
            let index = index as usize;
            return (GreedyPick::NonFinite { index, bits }, 0.0);
        }
        let value = f32::from_bits(bits);
        if value > best.1 {
            best = (GreedyPick::Token(u64::from(index)), value);
        }
    }
    best
}

use super::async_readback::status;
use super::*;
use crate::hip::ffi::atlas_hip_argmax_rows_v1;
use atlas_backend::implementer::readback;
use atlas_backend::{AsyncReadbackOperation, GreedyPick};

/// Words written per row by the argmax kernel: non-finite flag, index, bits.
const WORDS: usize = 3;

impl RocmDeviceMemory {
    /// `greedy_rows` reduced on the device; only `rows * 12` bytes come back.
    pub(super) fn greedy_rows_device(
        &mut self,
        logits: DeviceAllocationView<'_, RocmAllocation>,
        vocabulary: usize,
        rows: usize,
    ) -> Result<Vec<GreedyPick>, BackendError> {
        let count = match vocabulary.checked_mul(rows) {
            Some(v) => v,
            None => return Err(BackendError::AsyncReadbackTicket),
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
        let bytes = (rows * WORDS * 4) as u64;
        let scratch = match self.scratch(bytes) {
            Ok((pointer, _)) => pointer,
            Err(e) => return Err(e),
        };
        // SAFETY: the checked live, aligned view holds `rows * vocabulary` F32 values from
        // `offset`; `scratch` holds `bytes` device bytes and is distinct from the logits.
        let launched = unsafe {
            atlas_hip_argmax_rows_v1(origin, offset, vocabulary as u64, rows as u64, scratch, 0)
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
        let words = match self.async_readback.read_words(rows * WORDS) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let (picks, _) = words.as_chunks::<WORDS>();
        Ok(picks
            .iter()
            .map(|&[flag, index, bits]| match flag {
                0 => GreedyPick::Token(u64::from(index)),
                _ => GreedyPick::NonFinite {
                    index: index as usize,
                    bits,
                },
            })
            .collect())
    }
}

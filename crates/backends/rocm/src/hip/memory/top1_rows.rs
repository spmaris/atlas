use super::async_readback::{QUEUED_COPY_BYTES, status};
use super::*;
use crate::hip::ffi::atlas_hip_top1_rows_v2;
use atlas_backend::implementer::readback;
use atlas_backend::{AsyncReadbackOperation, GreedyPick};

/// Words written per row by the top-1 kernel: non-finite flag, index, bits, probability bits.
const WORDS: usize = 4;
/// Logits per segment of the kernel's reduction; mirrors `kSegment` in `atlas_top1_rows.hip`.
const SEGMENT: usize = 2048;
/// Workspace bytes per segment: a 16-byte record and a double.
const SEGMENT_BYTES: usize = 24;

impl RocmDeviceMemory {
    /// `top1_rows` reduced on the device; only `QUEUED_COPY_BYTES` come back for a usual step.
    pub(super) fn top1_rows_device(
        &mut self,
        logits: DeviceAllocationView<'_, RocmAllocation>,
        vocabulary: usize,
        rows: usize,
    ) -> Result<Vec<(GreedyPick, f32)>, BackendError> {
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
        let bytes = ((rows * WORDS * 4) as u64).max(QUEUED_COPY_BYTES);
        let work_bytes = (rows * vocabulary.div_ceil(SEGMENT) * SEGMENT_BYTES) as u64;
        // The output words come first, so the readback is unchanged; the workspace follows, and
        // `bytes` is a multiple of 16 so it keeps the allocation's alignment.
        let scratch = match self.scratch(bytes + work_bytes) {
            Ok((pointer, _)) => pointer,
            Err(e) => return Err(e),
        };
        // SAFETY: `scratch` holds `bytes + work_bytes` device bytes, so the offset stays inside it.
        let work = unsafe { scratch.cast::<u8>().add(bytes as usize) }.cast::<c_void>();
        // SAFETY: the checked live, aligned view holds `rows * vocabulary` F32 values from
        // `offset`; `scratch` holds `bytes` device bytes for the output and `work` holds
        // `work_bytes` after it, both distinct from the logits.
        let launched = unsafe {
            atlas_hip_top1_rows_v2(
                origin,
                offset,
                vocabulary as u64,
                rows as u64,
                scratch,
                0,
                work,
                work_bytes,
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
        let words = match self.async_readback.read_words(rows * WORDS) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let (tops, _) = words.as_chunks::<WORDS>();
        Ok(tops
            .iter()
            .map(|&[flag, index, bits, probability]| match flag {
                0 => (
                    GreedyPick::Token(u64::from(index)),
                    f32::from_bits(probability),
                ),
                _ => (
                    GreedyPick::NonFinite {
                        index: index as usize,
                        bits,
                    },
                    0.0,
                ),
            })
            .collect())
    }
}

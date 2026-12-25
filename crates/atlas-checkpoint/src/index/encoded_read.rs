//! Reads of tensors whose stored bytes are not the bytes the kernels take:
//! GGUF block layouts. The stored range is read whole, by the same direct or
//! buffered path as any payload, and rearranged on the calling thread, which
//! for read-ahead is a reader thread. Each disk miss pays for this once; the
//! copies in RAM and VRAM are in kernel order.

use std::{ops::Range, time::Instant};

use super::{CheckpointIndex, IndexedTensor, PayloadRangeRequest, payload_range_length};
use crate::{
    CheckpointError, OwnedTensorPayload, PayloadBuffer, PayloadReadTiming,
    gguf::SourceEncoding,
    payload_buffer::{obtain_payload_buffer, payload_length_to_usize},
    payload_read::{PayloadSpan, ShardFiles, read_payload_into},
    rearrange::{
        MXFP4_BLOCK_BYTES, MXFP4_CODE_BYTES, Q5_K_BLOCK_BYTES, Q5_K_COLUMNS, decode_q5_k_blocks,
        decode_q8_blocks, extract_mxfp4_codes, extract_mxfp4_scales, split_q8_rows, widen_bf16,
        widen_i32,
    },
};
use atlas_core::{Q8_BLOCK_BYTES, Q8_BLOCK_COLUMNS};

pub type TimedPayload = (OwnedTensorPayload, PayloadReadTiming);

/// Two tensors that lie interleaved in one stored range, with the byte lengths
/// the caller expects of them.
#[derive(Clone, Copy, Debug)]
pub struct SharedPairRequest<'a> {
    pub codes: &'a str,
    pub codes_byte_len: u64,
    pub scales: &'a str,
    pub scales_byte_len: u64,
}

const BLOCK: u64 = MXFP4_BLOCK_BYTES as u64;
const CODES: u64 = MXFP4_CODE_BYTES as u64;
/// Bytes of the F32 values of one Q8_0 block.
const Q8_VALUES: u64 = Q8_BLOCK_COLUMNS * 4;
const Q5_K_BLOCK: u64 = Q5_K_BLOCK_BYTES as u64;
/// Bytes of the F32 values of one Q5_K block.
const Q5_K_VALUES: u64 = Q5_K_COLUMNS as u64 * 4;

impl IndexedTensor {
    /// Bytes a read of the whole tensor returns, from its stored length.
    const fn decoded_length(&self, stored: u64) -> Option<u64> {
        match self.encoding {
            SourceEncoding::Plain | SourceEncoding::Q8Blocks { .. } => Some(stored),
            SourceEncoding::Q8Values => (stored / Q8_BLOCK_BYTES).checked_mul(Q8_VALUES),
            SourceEncoding::Q5KValues => (stored / Q5_K_BLOCK).checked_mul(Q5_K_VALUES),
            SourceEncoding::Bf16Values => stored.checked_mul(2),
            SourceEncoding::I32 => stored.checked_mul(2),
            SourceEncoding::Mxfp4Codes => Some(stored / BLOCK * CODES),
            SourceEncoding::Mxfp4Scales => Some(stored / BLOCK),
        }
    }

    /// Bytes on disk behind `decoded` bytes that a range read returns.
    #[must_use]
    pub const fn stored_length(&self, decoded: u64) -> u64 {
        let (decoded_unit, stored_unit) = self.unit();
        decoded / decoded_unit * stored_unit
    }

    /// Smallest `(decoded, stored)` byte counts that map to each other.
    const fn unit(&self) -> (u64, u64) {
        match self.encoding {
            SourceEncoding::Plain => (1, 1),
            SourceEncoding::Q8Blocks { row_blocks } => {
                let row = row_blocks * Q8_BLOCK_BYTES;
                (row, row)
            }
            SourceEncoding::Q8Values => (Q8_VALUES, Q8_BLOCK_BYTES),
            SourceEncoding::Q5KValues => (Q5_K_VALUES, Q5_K_BLOCK),
            SourceEncoding::Bf16Values => (4, 2),
            SourceEncoding::I32 => (8, 4),
            SourceEncoding::Mxfp4Codes => (CODES, BLOCK),
            SourceEncoding::Mxfp4Scales => (1, BLOCK),
        }
    }
}

struct StoredRange {
    buffer: PayloadBuffer,
    data: Range<usize>,
    timing: PayloadReadTiming,
}

impl StoredRange {
    fn bytes(&self) -> &[u8] {
        match self.buffer.window().get(self.data.clone()) {
            Some(value) => value,
            None => &[],
        }
    }
}

impl CheckpointIndex {
    pub(super) fn read_encoded_into(
        &self,
        indexed: &IndexedTensor,
        expected_byte_len: u64,
        window: Option<PayloadRangeRequest<'_>>,
        recycled: Option<PayloadBuffer>,
    ) -> Result<TimedPayload, CheckpointError> {
        let whole = match checked_length(indexed, expected_byte_len) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let (offset, length, shape) = match window {
            None => (0, whole, indexed.shape.as_slice()),
            Some(request) => (request.offset, request.length, request.shape),
        };
        match offset.checked_add(length) {
            Some(end) if end <= whole => {}
            _ => {
                return Err(CheckpointError::PayloadRangeOutOfBounds {
                    tensor: indexed.name.clone(),
                    offset,
                    length,
                    tensor_bytes: whole,
                });
            }
        }
        let (decoded_unit, stored_unit) = indexed.unit();
        if !offset.is_multiple_of(decoded_unit) || !length.is_multiple_of(decoded_unit) {
            return Err(CheckpointError::PayloadRangeSplitsBlock {
                tensor: indexed.name.clone(),
                offset,
                length,
            });
        }
        let start = indexed.location.absolute_range.start + offset / decoded_unit * stored_unit;
        let stored = start..start + length / decoded_unit * stored_unit;
        let stored = match self.read_stored(indexed, stored, None) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        decode(indexed, &stored, shape.to_vec(), length, recycled)
    }

    /// True when both tensors lie in the same stored range, so that
    /// [`Self::read_shared_pair_into`] gets both with one read.
    #[must_use]
    pub fn shares_stored_range(&self, codes: &str, scales: &str) -> bool {
        match (self.tensor_by_name(codes), self.tensor_by_name(scales)) {
            (Some(codes), Some(scales)) => {
                codes.encoding == SourceEncoding::Mxfp4Codes
                    && scales.encoding == SourceEncoding::Mxfp4Scales
                    && codes.location == scales.location
            }
            _ => false,
        }
    }

    /// Reads the one stored range of a codes tensor and its scales tensor and
    /// returns both payloads, each equal to its own read. `recycled` are the
    /// buffers to fill, as in `read_tensor_payload_exact_into`. `scratch`
    /// holds the stored bytes; pass the same one again to avoid allocating.
    /// The time of the shared work is reported once, with the codes.
    pub fn read_shared_pair_into(
        &self,
        request: SharedPairRequest<'_>,
        recycled: [Option<PayloadBuffer>; 2],
        scratch: &mut Option<PayloadBuffer>,
    ) -> Result<[TimedPayload; 2], CheckpointError> {
        if !self.shares_stored_range(request.codes, request.scales) {
            return Err(CheckpointError::NotASharedPair {
                codes: request.codes.to_owned(),
                scales: request.scales.to_owned(),
            });
        }
        let find = |name: &str, expected| match self.tensor_by_name(name) {
            Some(indexed) => match checked_length(indexed, expected) {
                Ok(length) => Ok((indexed, length)),
                Err(error) => Err(error),
            },
            None => Err(CheckpointError::UnknownTensor {
                tensor: name.to_owned(),
            }),
        };
        let (codes, codes_length) = match find(request.codes, request.codes_byte_len) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let (scales, scales_length) = match find(request.scales, request.scales_byte_len) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let range = codes.location.absolute_range.clone();
        let mut stored = match self.read_stored(codes, range, scratch.take()) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let [codes_buffer, scales_buffer] = recycled;
        let first = decode(
            codes,
            &stored,
            codes.shape.clone(),
            codes_length,
            codes_buffer,
        );
        stored.timing = PayloadReadTiming::default();
        let second = decode(
            scales,
            &stored,
            scales.shape.clone(),
            scales_length,
            scales_buffer,
        );
        *scratch = Some(stored.buffer);
        match (first, second) {
            (Ok(first), Ok(second)) => Ok([first, second]),
            (Err(error), _) | (_, Err(error)) => Err(error),
        }
    }

    fn read_stored(
        &self,
        indexed: &IndexedTensor,
        range: Range<u64>,
        recycled: Option<PayloadBuffer>,
    ) -> Result<StoredRange, CheckpointError> {
        let name = indexed.name.as_str();
        let shard = indexed.location.shard;
        let info = match self.shards.iter().find(|info| info.id == shard) {
            Some(value) => value,
            None => {
                return Err(CheckpointError::UnknownPayloadShard {
                    tensor: name.to_owned(),
                    shard,
                });
            }
        };
        let retained = match self.retained_shards.get(&shard) {
            Some(value) => value,
            None => {
                return Err(CheckpointError::MissingRetainedShard {
                    tensor: name.to_owned(),
                    shard,
                });
            }
        };
        let length = range.end - range.start;
        let length_usize = match payload_length_to_usize(name, length) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let span = match PayloadSpan::new(name, range.start, length) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let mut timing = PayloadReadTiming::default();
        let mut buffer =
            match obtain_payload_buffer(name, length, span.window_len, recycled, &mut timing) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
        let files = ShardFiles {
            buffered: &retained.file,
            direct: retained.direct.as_ref(),
            path: &info.path,
            shard,
        };
        let started = Instant::now();
        let read = read_payload_into(&files, name, range.start, length, &span, &mut buffer);
        timing.read_nanoseconds = started.elapsed().as_nanos();
        match read {
            Ok(data_offset) => Ok(StoredRange {
                buffer,
                data: data_offset..data_offset + length_usize,
                timing,
            }),
            Err(error) => Err(error),
        }
    }
}

/// The byte length of the whole tensor as its reads return it, checked against
/// what the caller expects.
fn checked_length(indexed: &IndexedTensor, expected: u64) -> Result<u64, CheckpointError> {
    let range = &indexed.location.absolute_range;
    let stored = match payload_range_length(&indexed.name, range) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    match indexed.decoded_length(stored) {
        Some(length) if length == expected => Ok(length),
        Some(length) => Err(CheckpointError::PayloadLengthMismatch {
            tensor: indexed.name.clone(),
            requested: expected,
            indexed: length,
        }),
        None => Err(CheckpointError::ShapeOverflow {
            tensor: indexed.name.clone(),
        }),
    }
}

/// Rearranges stored bytes into a payload. The time counts as read time: the
/// payload is not available before it.
fn decode(
    indexed: &IndexedTensor,
    stored: &StoredRange,
    shape: Vec<u64>,
    length: u64,
    recycled: Option<PayloadBuffer>,
) -> Result<TimedPayload, CheckpointError> {
    let name = indexed.name.as_str();
    let length_usize = match payload_length_to_usize(name, length) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let mut allocation = PayloadReadTiming::default();
    let mut buffer =
        match obtain_payload_buffer(name, length, length_usize, recycled, &mut allocation) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
    let started = Instant::now();
    let source = stored.bytes();
    let target = &mut buffer.window_mut()[..length_usize];
    match indexed.encoding {
        SourceEncoding::Plain => target.copy_from_slice(source),
        SourceEncoding::Q8Blocks { row_blocks } => {
            match payload_length_to_usize(name, row_blocks) {
                Ok(row_blocks) => split_q8_rows(source, row_blocks, target),
                Err(error) => return Err(error),
            }
        }
        SourceEncoding::Q8Values => decode_q8_blocks(source, target),
        SourceEncoding::Q5KValues => decode_q5_k_blocks(source, target),
        SourceEncoding::Bf16Values => widen_bf16(source, target),
        SourceEncoding::I32 => widen_i32(source, target),
        SourceEncoding::Mxfp4Codes => extract_mxfp4_codes(source, target),
        SourceEncoding::Mxfp4Scales => extract_mxfp4_scales(source, target),
    }
    let timing = PayloadReadTiming {
        allocation_nanoseconds: stored.timing.allocation_nanoseconds
            + allocation.allocation_nanoseconds,
        read_nanoseconds: stored.timing.read_nanoseconds + started.elapsed().as_nanos(),
    };
    let payload = OwnedTensorPayload::new(
        indexed.name.clone(),
        indexed.location.shard,
        indexed.location.absolute_range.clone(),
        indexed.dtype,
        shape,
        buffer,
        0..length_usize,
    );
    Ok((payload, timing))
}

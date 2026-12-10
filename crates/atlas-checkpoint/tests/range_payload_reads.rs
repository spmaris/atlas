mod support;

use atlas_checkpoint::{
    CheckpointError, CheckpointIndex, CheckpointSource, PayloadBuffer, PayloadRangeRequest,
};
use support::{require_ok, write_safetensors};

const ROWS: u64 = 5;
const ROW_BYTES: u64 = 1000;

fn fused() -> Vec<u8> {
    (0..ROWS * ROW_BYTES)
        .map(|index| (index as u8).wrapping_mul(31).wrapping_add(7))
        .collect()
}

fn open(directory: &tempfile::TempDir, data: &[u8]) -> CheckpointIndex {
    let path = directory.path().join("fused.safetensors");
    write_safetensors(&path, &[("fused", "U8", &[ROWS, ROW_BYTES], data)]);
    require_ok(CheckpointIndex::open(CheckpointSource::SingleFile(path)))
}

fn read_row(
    index: &CheckpointIndex,
    row: u64,
    recycled: Option<PayloadBuffer>,
) -> Result<atlas_checkpoint::OwnedTensorPayload, CheckpointError> {
    let request = PayloadRangeRequest {
        offset: row * ROW_BYTES,
        length: ROW_BYTES,
        shape: &[ROW_BYTES],
    };
    match index.read_tensor_payload_range_into("fused", ROWS * ROW_BYTES, request, recycled) {
        Ok((payload, _)) => Ok(payload),
        Err(error) => Err(error),
    }
}

#[test]
fn every_leading_index_reads_its_own_unaligned_bytes() {
    // Row starts 0, 1000, 2000, ... straddle page boundaries; direct reads
    // see the page-aligned superset, and the bytes are still exact.
    for directory in [
        require_ok(tempfile::tempdir_in(env!("CARGO_TARGET_TMPDIR"))),
        require_ok(tempfile::tempdir()),
    ] {
        let data = fused();
        let index = open(&directory, &data);
        for row in 0..ROWS {
            let payload = require_ok(read_row(&index, row, None));
            let start = (row * ROW_BYTES) as usize;
            assert_eq!(payload.bytes(), &data[start..start + ROW_BYTES as usize]);
            assert_eq!(payload.byte_len(), ROW_BYTES);
            assert_eq!(payload.shape(), &[ROW_BYTES]);
            assert_eq!(
                payload.absolute_range().end - payload.absolute_range().start,
                ROW_BYTES
            );
        }
    }
}

#[test]
fn a_range_reads_through_a_recycled_buffer_without_stale_bytes() {
    let directory = require_ok(tempfile::tempdir_in(env!("CARGO_TARGET_TMPDIR")));
    let data = fused();
    let index = open(&directory, &data);
    let mut buffer = Some(require_ok(read_row(&index, 4, None)).into_buffer());
    for row in [1, 3, 0, 2, 4] {
        let payload = require_ok(read_row(&index, row, buffer.take()));
        let start = (row * ROW_BYTES) as usize;
        assert_eq!(payload.bytes(), &data[start..start + ROW_BYTES as usize]);
        buffer = Some(payload.into_buffer());
    }
}

#[test]
fn an_odd_length_range_at_an_odd_offset_matches_the_whole_tensor_bytes() {
    let directory = require_ok(tempfile::tempdir_in(env!("CARGO_TARGET_TMPDIR")));
    let data = fused();
    let index = open(&directory, &data);
    let request = PayloadRangeRequest {
        offset: 4093,
        length: 3,
        shape: &[3],
    };
    let (payload, _) =
        require_ok(index.read_tensor_payload_range_into("fused", ROWS * ROW_BYTES, request, None));
    assert_eq!(payload.bytes(), &data[4093..4096]);
}

#[test]
fn ranges_past_the_tensor_or_overflowing_are_refused_before_any_read() {
    let directory = require_ok(tempfile::tempdir());
    let data = fused();
    let index = open(&directory, &data);
    for (offset, length) in [
        (ROWS * ROW_BYTES, 1),
        (4500, 501),
        (u64::MAX, 2),
        (1, u64::MAX),
    ] {
        let request = PayloadRangeRequest {
            offset,
            length,
            shape: &[1],
        };
        let result = index.read_tensor_payload_range_into("fused", ROWS * ROW_BYTES, request, None);
        assert!(
            matches!(result, Err(CheckpointError::PayloadRangeOutOfBounds { .. })),
            "range {offset}+{length}"
        );
    }
    let request = PayloadRangeRequest {
        offset: 0,
        length: 1,
        shape: &[1],
    };
    assert!(matches!(
        index.read_tensor_payload_range_into("fused", ROWS * ROW_BYTES + 1, request, None),
        Err(CheckpointError::PayloadLengthMismatch { .. })
    ));
    assert!(matches!(
        index.read_tensor_payload_range_into("missing", 1, request, None),
        Err(CheckpointError::UnknownTensor { .. })
    ));
}

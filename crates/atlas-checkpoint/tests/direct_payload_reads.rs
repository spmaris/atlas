mod support;

use std::{fs, path::PathBuf};

use atlas_checkpoint::{CheckpointError, CheckpointIndex, CheckpointSource, PayloadBuffer};
use support::{require_ok, write_safetensors};

/// A directory under the build's own temporary directory (normally a real
/// filesystem that accepts direct I/O), not under `/tmp`, which is often
/// `tmpfs` and refuses it.
fn build_directory_tempdir() -> tempfile::TempDir {
    require_ok(tempfile::tempdir_in(env!("CARGO_TARGET_TMPDIR")))
}

fn pattern(seed: u8, length: usize) -> Vec<u8> {
    (0..length)
        .map(|index| (index as u8).wrapping_mul(31).wrapping_add(seed))
        .collect()
}

struct Fixture {
    _directory: tempfile::TempDir,
    path: PathBuf,
    index: CheckpointIndex,
    big: Vec<u8>,
    small: Vec<u8>,
    odd: Vec<u8>,
}

fn fixture(directory: tempfile::TempDir) -> Fixture {
    let big = pattern(1, 3 * 4096 + 123);
    let small = pattern(2, 10);
    let odd = pattern(3, 4096);
    let path = directory.path().join("direct.safetensors");
    write_safetensors(
        &path,
        &[
            ("big", "U8", &[big.len() as u64], &big),
            ("small", "U8", &[small.len() as u64], &small),
            ("odd", "U8", &[odd.len() as u64], &odd),
        ],
    );
    let index = require_ok(CheckpointIndex::open(CheckpointSource::SingleFile(
        path.clone(),
    )));
    Fixture {
        _directory: directory,
        path,
        index,
        big,
        small,
        odd,
    }
}

fn assert_reads_match(fixture: &Fixture) {
    for (name, expected) in [
        ("big", &fixture.big),
        ("small", &fixture.small),
        ("odd", &fixture.odd),
    ] {
        let (payload, _) = require_ok(
            fixture
                .index
                .read_tensor_payload_exact_timed(name, expected.len() as u64),
        );
        assert_eq!(payload.bytes(), expected.as_slice(), "tensor {name}");
        assert_eq!(payload.byte_len(), expected.len() as u64);
    }
}

#[test]
fn unaligned_tensors_read_back_exactly_on_a_direct_capable_filesystem() {
    assert_reads_match(&fixture(build_directory_tempdir()));
}

#[test]
fn unaligned_tensors_read_back_exactly_where_direct_open_is_refused() {
    // `tmpfs` refuses `O_DIRECT`, so the index falls back to buffered reads;
    // on another filesystem this still checks the same bytes.
    assert_reads_match(&fixture(require_ok(tempfile::tempdir())));
}

#[test]
fn a_recycled_buffer_never_leaks_stale_bytes_into_a_smaller_tensor() {
    let fixture = fixture(build_directory_tempdir());
    let (big, _) = require_ok(
        fixture
            .index
            .read_tensor_payload_exact_timed("big", fixture.big.len() as u64),
    );
    let buffer = big.into_buffer();
    let capacity = buffer.capacity();

    let (small, _) = require_ok(fixture.index.read_tensor_payload_exact_into(
        "small",
        fixture.small.len() as u64,
        Some(buffer),
    ));
    assert_eq!(small.bytes(), fixture.small.as_slice());
    assert_eq!(small.byte_len(), fixture.small.len() as u64);

    let buffer = small.into_buffer();
    assert_eq!(buffer.capacity(), capacity);
    assert!(buffer.is_aligned());

    let (odd, _) = require_ok(fixture.index.read_tensor_payload_exact_into(
        "odd",
        fixture.odd.len() as u64,
        Some(buffer),
    ));
    assert_eq!(odd.bytes(), fixture.odd.as_slice());
}

#[test]
fn a_recycled_buffer_that_is_too_small_is_replaced_and_the_read_succeeds() {
    let fixture = fixture(build_directory_tempdir());
    let (small, _) = require_ok(
        fixture
            .index
            .read_tensor_payload_exact_timed("small", fixture.small.len() as u64),
    );
    let buffer = small.into_buffer();
    let small_capacity = buffer.capacity();
    assert!(PayloadBuffer::capacity_for(fixture.big.len() as u64) > Some(small_capacity));

    let (big, _) = require_ok(fixture.index.read_tensor_payload_exact_into(
        "big",
        fixture.big.len() as u64,
        Some(buffer),
    ));
    assert_eq!(big.bytes(), fixture.big.as_slice());
    assert!(big.into_buffer().capacity() > small_capacity);
}

#[test]
fn a_truncated_shard_is_a_short_read_on_the_direct_path() {
    let fixture = fixture(build_directory_tempdir());
    let length = require_ok(fs::metadata(&fixture.path)).len();
    let file = require_ok(fs::OpenOptions::new().write(true).open(&fixture.path));
    require_ok(file.set_len(length - 100));

    let result = fixture
        .index
        .read_tensor_payload_exact_timed("odd", fixture.odd.len() as u64);
    match result {
        Err(CheckpointError::PayloadShortRead {
            requested, read, ..
        }) => {
            assert_eq!(requested, fixture.odd.len() as u64);
            assert_eq!(read, fixture.odd.len() as u64 - 100);
        }
        Err(error) => panic!("unexpected error: {error:?}"),
        Ok(_) => panic!("truncated read unexpectedly succeeded"),
    }
}

#[test]
fn range_reads_equal_the_same_slice_of_a_whole_tensor_read() {
    let fixture = fixture(build_directory_tempdir());
    let total = fixture.big.len() as u64;
    for (offset, length) in [(0, 100_u64), (4090, 200), (total - 100, 100), (0, total)] {
        let bytes = require_ok(
            fixture
                .index
                .read_tensor_range_exact("big", total, offset, length),
        );
        let begin = offset as usize;
        assert_eq!(
            bytes.as_slice(),
            &fixture.big[begin..begin + length as usize],
            "offset {offset} length {length}"
        );
    }
    assert!(
        require_ok(
            fixture
                .index
                .read_tensor_range_exact("big", total, total, 0)
        )
        .is_empty()
    );
}

#[test]
fn range_reads_refuse_ranges_outside_the_tensor() {
    let fixture = fixture(build_directory_tempdir());
    let total = fixture.big.len() as u64;
    for (offset, length) in [
        (total - 99, 100_u64),
        (total + 1, 0),
        (u64::MAX, 2),
        (1, u64::MAX),
    ] {
        match fixture
            .index
            .read_tensor_range_exact("big", total, offset, length)
        {
            Err(CheckpointError::PayloadRangeOutOfBounds { .. }) => {}
            other => panic!("expected out-of-bounds for {offset}+{length}, got {other:?}"),
        }
    }
    assert!(matches!(
        fixture
            .index
            .read_tensor_range_exact("big", total - 1, 0, 1),
        Err(CheckpointError::PayloadLengthMismatch { .. })
    ));
    assert!(matches!(
        fixture
            .index
            .read_tensor_range_exact("missing", total, 0, 1),
        Err(CheckpointError::UnknownTensor { .. })
    ));
}

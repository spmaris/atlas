use std::ops::Range;

use super::{ShardId, next_tensor_count, payload_range_length, shard_id_from_index};
use crate::CheckpointError;
use crate::payload_buffer::{allocate_payload_buffer, payload_length_to_usize};
use crate::payload_read::{PayloadSpan, ShardFiles, next_payload_offset, read_payload_into};

fn read_buffered(
    file: &std::fs::File,
    path: &std::path::Path,
    shard: ShardId,
    start: u64,
    length: u64,
) -> Result<(), CheckpointError> {
    let files = ShardFiles {
        buffered: file,
        direct: None,
        path,
        shard,
    };
    let span = match PayloadSpan::new("weight", start, length) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let mut buffer = match allocate_payload_buffer("weight", length) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    match read_payload_into(&files, "weight", start, length, &span, &mut buffer) {
        Ok(_) => Ok(()),
        Err(error) => Err(error),
    }
}

/// Linux permits opening a directory read-only but rejects `read_at` on it,
/// which yields a genuine positioned-read failure without any descriptor
/// manipulation or unsafe code.
#[cfg(target_os = "linux")]
#[test]
fn positioned_read_failure_preserves_io_source() {
    let directory = match tempfile::tempdir() {
        Ok(value) => value,
        Err(error) => panic!("cannot create temporary directory: {error:?}"),
    };
    let file = match std::fs::File::open(directory.path()) {
        Ok(value) => value,
        Err(error) => panic!("cannot open directory descriptor: {error:?}"),
    };

    let result = read_buffered(&file, directory.path(), ShardId(3), 17, 4);

    match result {
        Ok(()) => panic!("directory read unexpectedly succeeded"),
        Err(CheckpointError::PayloadRead {
            tensor,
            shard,
            offset,
            requested,
            read,
            source,
            ..
        }) => {
            assert_eq!(tensor, "weight");
            assert_eq!(shard, ShardId(3));
            assert_eq!(offset, 17);
            assert_eq!(requested, 4);
            assert_eq!(read, 0);
            assert!(source.raw_os_error().is_some());
        }
        Err(error) => panic!("unexpected error: {error:?}"),
    }
}

#[test]
fn positioned_read_reports_a_truncated_payload_as_a_short_read() {
    let directory = match tempfile::tempdir() {
        Ok(value) => value,
        Err(error) => panic!("cannot create temporary directory: {error:?}"),
    };
    let path = directory.path().join("short.bin");
    match std::fs::write(&path, [1_u8, 2, 3]) {
        Ok(()) => {}
        Err(error) => panic!("cannot write fixture: {error:?}"),
    }
    let file = match std::fs::File::open(&path) {
        Ok(value) => value,
        Err(error) => panic!("cannot open fixture: {error:?}"),
    };

    let result = read_buffered(&file, &path, ShardId(0), 0, 5);

    assert!(matches!(
        result,
        Err(CheckpointError::PayloadShortRead {
            requested: 5,
            read: 3,
            ..
        })
    ));
}

#[test]
fn cardinality_overflow_uses_specific_checkpoint_errors() {
    let shard_result = shard_id_from_index(u32::MAX as usize + 1);
    assert!(matches!(
        shard_result,
        Err(CheckpointError::TooManyShards { .. })
    ));
    assert!(matches!(
        next_tensor_count(u64::MAX),
        Err(CheckpointError::TooManyTensors { count: u64::MAX })
    ));
}

#[test]
fn payload_range_and_offset_arithmetic_is_checked() {
    let invalid_range = Range { start: 9, end: 4 };
    assert!(matches!(
        payload_range_length("weight", &invalid_range),
        Err(CheckpointError::InvalidPayloadRange {
            start: 9,
            end: 4,
            ..
        })
    ));
    assert!(matches!(
        next_payload_offset("weight", u64::MAX, 1),
        Err(CheckpointError::PayloadOffsetOverflow {
            offset: u64::MAX,
            read: 1,
            ..
        })
    ));
}

#[cfg(target_pointer_width = "32")]
#[test]
fn payload_length_conversion_rejects_unrepresentable_u64() {
    assert!(matches!(
        payload_length_to_usize("weight", u64::MAX),
        Err(CheckpointError::PayloadLengthConversion {
            length: u64::MAX,
            ..
        })
    ));
}

#[cfg(target_pointer_width = "64")]
#[test]
fn payload_length_conversion_accepts_u64_on_the_supported_platform() {
    assert!(matches!(payload_length_to_usize("weight", 7), Ok(7)));
}

#[cfg(target_pointer_width = "64")]
#[test]
fn payload_allocation_failure_is_typed() {
    assert!(matches!(
        allocate_payload_buffer("weight", u64::MAX),
        Err(CheckpointError::PayloadAllocation {
            length: u64::MAX,
            ..
        })
    ));
}

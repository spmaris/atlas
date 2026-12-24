mod support;

use std::{fs, fs::OpenOptions};

#[cfg(target_os = "linux")]
use std::os::unix::fs::MetadataExt;

use atlas_checkpoint::{CheckpointError, CheckpointIndex, CheckpointSource};
use atlas_core::StoredDType;
use support::{require_ok, two_shard_checkpoint, write_safetensors};

/// `/proc/self/fd/N` resolves through the descriptor rather than through a
/// pathname, so a renamed shard is still counted and an unlinked shard is not
/// misattributed to a replacement file.
#[cfg(target_os = "linux")]
fn open_descriptor_count_for_inode(inode: u64) -> usize {
    let entries = match fs::read_dir("/proc/self/fd") {
        Ok(value) => value,
        Err(error) => panic!("cannot enumerate /proc/self/fd: {error:?}"),
    };
    let mut count = 0_usize;
    for entry in entries {
        let entry = match entry {
            Ok(value) => value,
            Err(_) => continue,
        };
        match fs::metadata(entry.path()) {
            Ok(metadata) if metadata.ino() == inode => count += 1,
            Ok(_) | Err(_) => {}
        }
    }
    count
}

#[cfg(target_os = "linux")]
#[test]
fn retained_shard_descriptor_survives_rename_and_unlink() {
    let directory = require_ok(tempfile::tempdir());
    let path = directory.path().join("retained.safetensors");
    write_safetensors(&path, &[("weight", "U8", &[4_u64], &[9, 8, 7, 6])]);
    let index = require_ok(CheckpointIndex::open(CheckpointSource::SingleFile(
        path.clone(),
    )));
    let renamed = directory.path().join("renamed.safetensors");
    require_ok(fs::rename(&path, &renamed));

    let after_rename = require_ok(index.read_tensor_payload_exact("weight", 4));
    assert_eq!(after_rename.bytes(), &[9, 8, 7, 6]);

    require_ok(fs::remove_file(&renamed));

    let after_unlink = require_ok(index.read_tensor_payload_exact("weight", 4));
    assert_eq!(after_unlink.bytes(), &[9, 8, 7, 6]);
}

#[cfg(target_os = "linux")]
#[test]
fn index_retains_a_bounded_descriptor_set_per_shard_until_drop() {
    let fixture = two_shard_checkpoint();
    let index = require_ok(CheckpointIndex::open(CheckpointSource::Manifest(
        fixture.manifest.clone(),
    )));
    let mut shard_inodes = Vec::new();
    for shard in index.shards() {
        let metadata = require_ok(fs::metadata(shard.path()));
        shard_inodes.push(metadata.ino());
    }
    assert_eq!(shard_inodes.len(), 2);

    for _ in 0..3 {
        require_ok(index.read_tensor_payload_exact("model.embed_tokens.weight", 4));
        require_ok(index.read_tensor_payload_exact("model.layers.0.experts.0.down.weight", 4));
    }

    // One buffered descriptor per shard, plus its `O_DIRECT` twin where the
    // filesystem allows one. Repeated reads never open more.
    for inode in &shard_inodes {
        let count = open_descriptor_count_for_inode(*inode);
        assert!(
            (1..=2).contains(&count),
            "unexpected descriptor count {count}"
        );
    }

    drop(index);

    for inode in &shard_inodes {
        assert_eq!(open_descriptor_count_for_inode(*inode), 0);
    }
}

#[test]
fn manifest_resolves_tensors_across_two_shards() {
    let fixture = two_shard_checkpoint();
    let index = require_ok(CheckpointIndex::open(CheckpointSource::Manifest(
        fixture.manifest,
    )));

    assert_eq!(index.shards().len(), 2);
    assert!(index.tensor_by_name("model.embed_tokens.weight").is_some());
    assert!(
        index
            .tensor_by_name("model.layers.0.experts.0.down.weight")
            .is_some()
    );
}

#[test]
fn standalone_file_is_a_one_shard_model_index_with_absolute_ranges() {
    let directory = require_ok(tempfile::tempdir());
    let path = directory.path().join("model.safetensors");
    write_safetensors(&path, &[("weight", "F16", &[2_u64], &[1, 2, 3, 4])]);
    let index = require_ok(CheckpointIndex::open(CheckpointSource::SingleFile(path)));
    let tensor = match index.tensor_by_name("weight") {
        Some(value) => value,
        None => unreachable!(),
    };

    assert_eq!(index.shards().len(), 1);
    assert_eq!(
        tensor.location().absolute_range().end - tensor.location().absolute_range().start,
        4
    );
}

#[test]
fn manifest_rejects_a_shard_path_that_escapes_the_checkpoint_root() {
    let directory = require_ok(tempfile::tempdir());
    let manifest = directory.path().join("model.safetensors.index.json");
    require_ok(fs::write(
        &manifest,
        r#"{"weight_map":{"weight":"../outside.safetensors"}}"#,
    ));

    let result = CheckpointIndex::open(CheckpointSource::Manifest(manifest));
    assert!(matches!(
        result,
        Err(CheckpointError::ShardPathEscape { .. })
    ));
}

#[test]
fn index_rejects_a_truncated_header() {
    let directory = require_ok(tempfile::tempdir());
    let path = directory.path().join("truncated.safetensors");
    let mut bytes = 20_u64.to_le_bytes().to_vec();
    bytes.extend_from_slice(b"{}");
    require_ok(fs::write(&path, bytes));

    let result = CheckpointIndex::open(CheckpointSource::SingleFile(path));
    assert!(matches!(
        result,
        Err(CheckpointError::TruncatedHeader { .. })
    ));
}

#[test]
fn manifest_rejects_a_tensor_missing_from_its_declared_shard() {
    let directory = require_ok(tempfile::tempdir());
    let shard = directory.path().join("one.safetensors");
    write_safetensors(&shard, &[("present", "F16", &[1_u64], &[0, 0])]);
    let manifest = directory.path().join("model.safetensors.index.json");
    require_ok(fs::write(
        &manifest,
        r#"{"weight_map":{"missing":"one.safetensors"}}"#,
    ));

    let result = CheckpointIndex::open(CheckpointSource::Manifest(manifest));
    assert!(matches!(
        result,
        Err(CheckpointError::ManifestTensorMissing { .. })
    ));
}

#[test]
fn index_rejects_a_tensor_range_past_the_shard_end() {
    let directory = require_ok(tempfile::tempdir());
    let path = directory.path().join("bad.safetensors");
    let header = r#"{"weight":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#;
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header.as_bytes());
    bytes.extend_from_slice(&[0_u8; 4]);
    require_ok(fs::write(&path, bytes));

    let result = CheckpointIndex::open(CheckpointSource::SingleFile(path));
    assert!(matches!(
        result,
        Err(CheckpointError::TensorRangePastEnd { .. })
    ));
}

#[test]
fn manifest_rejects_duplicate_tensor_metadata_across_referenced_shards() {
    let directory = require_ok(tempfile::tempdir());
    write_safetensors(
        &directory.path().join("one.safetensors"),
        &[("duplicate", "F16", &[1_u64], &[0, 0])],
    );
    write_safetensors(
        &directory.path().join("two.safetensors"),
        &[
            ("duplicate", "F16", &[1_u64], &[0, 0]),
            ("other", "F16", &[1_u64], &[0, 0]),
        ],
    );
    let manifest = directory.path().join("model.safetensors.index.json");
    require_ok(fs::write(
        &manifest,
        r#"{"weight_map":{"duplicate":"one.safetensors","other":"two.safetensors"}}"#,
    ));

    let result = CheckpointIndex::open(CheckpointSource::Manifest(manifest));
    assert!(matches!(
        result,
        Err(CheckpointError::DuplicateTensor { tensor }) if tensor == "duplicate"
    ));
}

#[test]
fn manifest_resolves_a_nested_shard_that_remains_inside_the_root() {
    let directory = require_ok(tempfile::tempdir());
    let nested = directory.path().join("nested");
    require_ok(fs::create_dir(&nested));
    write_safetensors(
        &nested.join("one.safetensors"),
        &[("weight", "F16", &[1_u64], &[0, 0])],
    );
    let manifest = directory.path().join("model.safetensors.index.json");
    require_ok(fs::write(
        &manifest,
        r#"{"weight_map":{"weight":"nested/one.safetensors"}}"#,
    ));

    let index = require_ok(CheckpointIndex::open(CheckpointSource::Manifest(manifest)));
    assert_eq!(index.tensors().count(), 1);
}

#[test]
fn index_accepts_f8_e8m0_tensor_metadata() {
    let directory = require_ok(tempfile::tempdir());
    let path = directory.path().join("scale.safetensors");
    write_safetensors(&path, &[("scale", "F8_E8M0", &[2_u64], &[1, 2])]);

    let index = require_ok(CheckpointIndex::open(CheckpointSource::SingleFile(path)));
    let dtype = index.tensor_by_name("scale").map(|tensor| tensor.dtype());
    assert_eq!(dtype, Some(StoredDType::F8E8M0));
}

#[test]
fn index_rejects_overlapping_payload_relative_tensor_ranges() {
    let directory = require_ok(tempfile::tempdir());
    let path = directory.path().join("overlap.safetensors");
    let header = r#"{"first":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"second":{"dtype":"F32","shape":[1],"data_offsets":[2,6]}}"#;
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header.as_bytes());
    bytes.extend_from_slice(&[0_u8; 6]);
    require_ok(fs::write(&path, bytes));

    let result = CheckpointIndex::open(CheckpointSource::SingleFile(path));
    assert!(matches!(
        result,
        Err(CheckpointError::OverlappingTensorRanges { first, second, .. })
            if first == "first" && second == "second"
    ));
}

#[test]
fn index_rejects_duplicate_tensor_keys_in_one_safetensors_header() {
    let directory = require_ok(tempfile::tempdir());
    let path = directory.path().join("duplicate-key.safetensors");
    let header = r#"{"weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header.as_bytes());
    bytes.extend_from_slice(&[0_u8; 4]);
    require_ok(fs::write(&path, bytes));

    let result = CheckpointIndex::open(CheckpointSource::SingleFile(path));

    assert!(matches!(
        result,
        Err(CheckpointError::DuplicateTensor { tensor }) if tensor == "weight"
    ));
}

#[test]
fn manifest_rejects_duplicate_tensor_keys_in_weight_map_json() {
    let directory = require_ok(tempfile::tempdir());
    let manifest = directory.path().join("model.safetensors.index.json");
    require_ok(fs::write(
        &manifest,
        r#"{"weight_map":{"weight":"one.safetensors","weight":"two.safetensors"}}"#,
    ));

    let result = CheckpointIndex::open(CheckpointSource::Manifest(manifest));

    assert!(matches!(
        result,
        Err(CheckpointError::DuplicateTensor { tensor }) if tensor == "weight"
    ));
}

#[test]
fn exact_payload_read_returns_owned_bytes_and_indexed_facts() {
    let directory = require_ok(tempfile::tempdir());
    let path = directory.path().join("facts.safetensors");
    write_safetensors(&path, &[("weight", "F16", &[2_u64], &[1, 2, 3, 4])]);
    let index = require_ok(CheckpointIndex::open(CheckpointSource::SingleFile(path)));
    let indexed = match index.tensor_by_name("weight") {
        Some(value) => value,
        None => panic!("indexed tensor missing"),
    };
    let expected_range = indexed.location().absolute_range().clone();
    let expected_shard = indexed.location().shard();

    let payload = require_ok(index.read_tensor_payload_exact("weight", 4));

    assert_eq!(payload.logical_name(), "weight");
    assert_eq!(payload.shard_id(), expected_shard);
    assert_eq!(payload.absolute_range(), &expected_range);
    assert_eq!(payload.stored_dtype(), StoredDType::F16);
    assert_eq!(payload.shape(), &[2]);
    assert_eq!(payload.bytes(), &[1, 2, 3, 4]);
}

#[test]
fn manifest_payload_read_opens_only_the_declared_shard() {
    let directory = require_ok(tempfile::tempdir());
    let first = directory.path().join("first.safetensors");
    let second = directory.path().join("second.safetensors");
    write_safetensors(&first, &[("first", "U8", &[3_u64], &[1, 2, 3])]);
    write_safetensors(&second, &[("second", "U8", &[3_u64], &[7, 8, 9])]);
    let manifest = directory.path().join("model.safetensors.index.json");
    require_ok(fs::write(
        &manifest,
        r#"{"weight_map":{"first":"first.safetensors","second":"second.safetensors"}}"#,
    ));
    let index = require_ok(CheckpointIndex::open(CheckpointSource::Manifest(manifest)));
    require_ok(fs::remove_file(first));

    let payload = require_ok(index.read_tensor_payload_exact("second", 3));

    assert_eq!(payload.bytes(), &[7, 8, 9]);
    assert_eq!(payload.shard_id(), index.shards()[1].id());
}

#[test]
fn exact_payload_read_does_not_include_an_adjacent_tensor() {
    let directory = require_ok(tempfile::tempdir());
    let path = directory.path().join("adjacent.safetensors");
    write_safetensors(
        &path,
        &[
            ("first", "U8", &[3_u64], &[1, 2, 3]),
            ("second", "U8", &[3_u64], &[4, 5, 6]),
        ],
    );
    let index = require_ok(CheckpointIndex::open(CheckpointSource::SingleFile(path)));

    let first = require_ok(index.read_tensor_payload_exact("first", 3));

    assert_eq!(first.bytes(), &[1, 2, 3]);
}

#[test]
fn truncation_after_indexing_is_a_typed_short_read() {
    let directory = require_ok(tempfile::tempdir());
    let path = directory.path().join("truncated-after-index.safetensors");
    write_safetensors(&path, &[("weight", "U8", &[4_u64], &[1, 2, 3, 4])]);
    let index = require_ok(CheckpointIndex::open(CheckpointSource::SingleFile(
        path.clone(),
    )));
    let range = match index.tensor_by_name("weight") {
        Some(tensor) => tensor.location().absolute_range().clone(),
        None => panic!("indexed tensor missing"),
    };
    let file = require_ok(OpenOptions::new().write(true).open(path));
    require_ok(file.set_len(range.start + 2));

    let result = index.read_tensor_payload_exact("weight", 4);

    assert!(matches!(
        result,
        Err(CheckpointError::PayloadShortRead {
            tensor,
            requested: 4,
            read: 2,
            ..
        }) if tensor == "weight"
    ));
}

#[test]
fn unknown_payload_tensor_is_a_typed_error() {
    let directory = require_ok(tempfile::tempdir());
    let path = directory.path().join("known.safetensors");
    write_safetensors(&path, &[("known", "U8", &[1_u64], &[1])]);
    let index = require_ok(CheckpointIndex::open(CheckpointSource::SingleFile(path)));

    assert!(matches!(
        index.read_tensor_payload_exact("missing", 1),
        Err(CheckpointError::UnknownTensor { tensor }) if tensor == "missing"
    ));
}

#[cfg(target_os = "linux")]
#[test]
fn replacing_the_shard_pathname_does_not_redirect_a_retained_read() {
    let directory = require_ok(tempfile::tempdir());
    let path = directory.path().join("replaced.safetensors");
    write_safetensors(&path, &[("weight", "U8", &[3_u64], &[1, 2, 3])]);
    let index = require_ok(CheckpointIndex::open(CheckpointSource::SingleFile(
        path.clone(),
    )));
    require_ok(fs::remove_file(&path));
    write_safetensors(&path, &[("weight", "U8", &[3_u64], &[9, 9, 9])]);

    let payload = require_ok(index.read_tensor_payload_exact("weight", 3));

    assert_eq!(payload.bytes(), &[1, 2, 3]);
}

#[test]
fn requested_and_indexed_payload_lengths_must_match() {
    let directory = require_ok(tempfile::tempdir());
    let path = directory.path().join("length.safetensors");
    write_safetensors(&path, &[("weight", "U8", &[3_u64], &[1, 2, 3])]);
    let index = require_ok(CheckpointIndex::open(CheckpointSource::SingleFile(path)));

    assert!(matches!(
        index.read_tensor_payload_exact("weight", 2),
        Err(CheckpointError::PayloadLengthMismatch {
            tensor,
            requested: 2,
            indexed: 3,
        }) if tensor == "weight"
    ));
}

#[test]
fn timed_payload_read_returns_the_same_payload_as_the_untimed_read() {
    let directory = require_ok(tempfile::tempdir());
    let path = directory.path().join("timed.safetensors");
    write_safetensors(&path, &[("weight", "U8", &[4_u64], &[9, 8, 7, 6])]);
    let index = require_ok(CheckpointIndex::open(CheckpointSource::SingleFile(path)));

    let untimed = require_ok(index.read_tensor_payload_exact("weight", 4));
    let (timed, _timing) = require_ok(index.read_tensor_payload_exact_timed("weight", 4));
    assert_eq!(timed.bytes(), untimed.bytes());
    assert_eq!(timed.absolute_range(), untimed.absolute_range());
    assert_eq!(timed.shape(), untimed.shape());

    assert!(matches!(
        index.read_tensor_payload_exact_timed("weight", 5),
        Err(CheckpointError::PayloadLengthMismatch { .. })
    ));
}

#[cfg(unix)]
#[test]
fn manifest_accepts_a_symlinked_shard_that_resolves_outside_the_root() {
    let outside = require_ok(tempfile::tempdir());
    let target = outside.path().join("original.safetensors");
    write_safetensors(&target, &[("weight", "F16", &[1_u64], &[0, 0])]);
    let root = require_ok(tempfile::tempdir());
    require_ok(std::os::unix::fs::symlink(
        &target,
        root.path().join("model.safetensors"),
    ));
    let manifest = root.path().join("model.safetensors.index.json");
    require_ok(fs::write(
        &manifest,
        r#"{"weight_map":{"weight":"model.safetensors"}}"#,
    ));

    let index = require_ok(CheckpointIndex::open(CheckpointSource::Manifest(manifest)));
    assert_eq!(index.tensors().count(), 1);
}

#[cfg(unix)]
#[test]
fn manifest_still_rejects_a_dotdot_name_that_points_at_a_symlink() {
    let outside = require_ok(tempfile::tempdir());
    write_safetensors(
        &outside.path().join("original.safetensors"),
        &[("weight", "F16", &[1_u64], &[0, 0])],
    );
    let root = outside.path().join("root");
    require_ok(fs::create_dir(&root));
    let manifest = root.join("model.safetensors.index.json");
    require_ok(fs::write(
        &manifest,
        r#"{"weight_map":{"weight":"../original.safetensors"}}"#,
    ));
    assert!(matches!(
        CheckpointIndex::open(CheckpointSource::Manifest(manifest)),
        Err(CheckpointError::ShardPathEscape { .. })
    ));
}

#[test]
fn a_missing_shard_is_accepted_only_when_all_its_tensors_may_be_absent() {
    let directory = require_ok(tempfile::tempdir());
    let shard = directory.path().join("b.safetensors");
    write_safetensors(&shard, &[("text.weight", "U8", &[1_u64], &[7])]);
    let manifest = directory.path().join("model.safetensors.index.json");
    require_ok(fs::write(
        &manifest,
        r#"{"weight_map":{
            "image.a":"a.safetensors","image.b":"a.safetensors","text.weight":"b.safetensors"
        }}"#,
    ));
    let source = || CheckpointSource::Manifest(manifest.clone());

    let index = require_ok(CheckpointIndex::open_with_absent(source(), |name| {
        name.starts_with("image.")
    }));
    assert!(index.absent_tensors().eq(["image.a", "image.b"]));
    assert_eq!(index.shards().len(), 1);
    assert_eq!(index.tensors().len(), 1);
    let payload = require_ok(index.read_tensor_payload_exact("text.weight", 1));
    assert_eq!(payload.bytes(), &[7]);

    for refused in [
        CheckpointIndex::open(source()),
        CheckpointIndex::open_with_absent(source(), |name| name == "image.a"),
    ] {
        assert!(matches!(refused, Err(CheckpointError::Io { .. })));
    }

    // A shard that is present is read whatever the predicate says.
    let complete = require_ok(CheckpointIndex::open_with_absent(source(), |_| true));
    assert!(complete.tensor_by_name("text.weight").is_some());
}

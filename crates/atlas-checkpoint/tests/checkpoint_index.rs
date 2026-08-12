mod support;

use std::fs;

use atlas_checkpoint::{CheckpointError, CheckpointIndex, CheckpointSource};
use atlas_core::StoredDType;
use support::{require_ok, two_shard_checkpoint, write_safetensors};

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

use std::fs;

use atlas_checkpoint::{CheckpointError, read_quant_manifest};
use atlas_testkit::ok as require_ok;

fn write_manifest(contents: &str) -> tempfile::TempDir {
    let directory = require_ok(tempfile::tempdir());
    require_ok(fs::write(
        directory.path().join("quant_manifest.json"),
        contents,
    ));
    directory
}

#[test]
fn absent_manifest_is_none() {
    let directory = require_ok(tempfile::tempdir());
    assert!(require_ok(read_quant_manifest(directory.path())).is_none());
}

#[test]
fn manifest_fields_are_exposed_and_unknown_fields_are_ignored() {
    let directory = write_manifest(
        r#"{"schema":"atlas.qwen4-q4-pack/v1","files":{},"quantization":{"name":"x",
        "value_format":"e2m1","block_size":16,"scale_dtype":"F8_E4M3","tensor_scale":true}}"#,
    );
    let manifest = require_ok(read_quant_manifest(directory.path()));
    let manifest = manifest.expect("manifest is present");
    assert_eq!(manifest.schema(), "atlas.qwen4-q4-pack/v1");
    assert_eq!(manifest.value_format(), "e2m1");
    assert_eq!(manifest.block_size(), 16);
    assert_eq!(manifest.scale_dtype(), "F8_E4M3");
    assert!(manifest.tensor_scale());
}

#[test]
fn manifest_missing_a_field_is_malformed() {
    let directory = write_manifest(
        r#"{"schema":"s","quantization":{"value_format":"e2m1","block_size":16,"scale_dtype":"F8_E4M3"}}"#,
    );
    assert!(matches!(
        read_quant_manifest(directory.path()),
        Err(CheckpointError::MalformedJson { .. })
    ));
}

#[test]
fn unreadable_manifest_is_an_io_error() {
    let directory = require_ok(tempfile::tempdir());
    require_ok(fs::create_dir(directory.path().join("quant_manifest.json")));
    assert!(matches!(
        read_quant_manifest(directory.path()),
        Err(CheckpointError::Io { .. })
    ));
}

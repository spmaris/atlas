//! GGUF files on the command line.

use std::{path::Path, process::Command};

use atlas_testkit::{
    deepseek_adapter_fixture::adapter_tiny, deepseek_gguf_fixture::DenseStorage, ok,
};

fn run(arguments: &[&str], checkpoint: &Path) -> (bool, String, String) {
    let output = ok(Command::new(env!("CARGO_BIN_EXE_atlas-cli"))
        .args(arguments)
        .arg("--checkpoint")
        .arg(checkpoint)
        .output());
    (
        output.status.success(),
        String::from_utf8_lossy(&output.stdout).into_owned(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

#[test]
fn a_split_file_is_inspected_and_planned() {
    let tiny = adapter_tiny(5).as_gguf(DenseStorage::Q8_0, 3);
    let (done, listing, errors) = run(&["inspect-checkpoint"], &tiny.path);
    assert!(done, "{errors}");
    assert!(
        listing.contains("architecture=deepseek4 parts=3"),
        "{listing}"
    );
    assert!(listing.contains("type=MXFP4"), "{listing}");
    let (done, plan, errors) = run(&["plan", "--model", "deepseek"], &tiny.path);
    assert!(done, "{errors}");
    assert!(!plan.is_empty());
}

#[test]
fn missing_settings_are_named() {
    let tiny = adapter_tiny(5).as_gguf_with(DenseStorage::Bf16, 1, |key| {
        !key.ends_with("hash_layer_count") && !key.ends_with("sliding_window")
    });
    let (done, _, errors) = run(&["plan", "--model", "deepseek"], &tiny.path);
    assert!(!done);
    assert!(errors.contains("deepseek4.hash_layer_count"), "{errors}");
    assert!(
        errors.contains("deepseek4.attention.sliding_window"),
        "{errors}"
    );
}

#[test]
fn bench_asks_for_the_tokenizer_beside_the_file() {
    let tiny = adapter_tiny(5).as_gguf(DenseStorage::Bf16, 1);
    let (done, _, errors) = run(
        &["bench", "--backend", "cpu", "--output", "unused.json"],
        &tiny.path,
    );
    assert!(!done);
    assert!(errors.contains("tokenizer.json"), "{errors}");
}

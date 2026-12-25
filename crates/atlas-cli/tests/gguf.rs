//! GGUF files on the command line.

use std::{path::Path, process::Command};

use atlas_testkit::{
    deepseek_adapter_fixture::adapter_tiny,
    deepseek_gguf_fixture::DenseStorage,
    deepseek_v41_engine_fixture::{EngineTiny, exact_config, with_engram},
    deepseek_v41_gguf_fixture::{GgufForm, TablePlace, TableStorage, V41Gguf},
    ok,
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

fn v41(place: TablePlace) -> V41Gguf {
    let mut config = with_engram(exact_config());
    config["engram_head_dim"] = 256.into();
    EngineTiny::new(config).as_gguf(GgufForm {
        dense: DenseStorage::Q8_0,
        table: TableStorage::Q5K,
        place,
    })
}

const PLAN_V41: [&str; 3] = ["plan", "--model", "deepseek-v41"];

#[test]
fn v41_files_are_planned_with_the_table_as_a_part_or_apart() {
    let whole = v41(TablePlace::SameFile);
    let (done, plan, errors) = run(&PLAN_V41, &whole.path);
    assert!(done, "{errors}");
    let renamed = v41(TablePlace::RenamedToLastPart);
    let (done, other, errors) = run(&PLAN_V41, &renamed.path);
    assert!(done, "{errors}");
    assert_eq!(other, plan);

    let apart = v41(TablePlace::Apart);
    let table = apart.root().join("tables.gguf_file");
    let table = table.to_string_lossy();
    let (done, other, errors) = run(&[&PLAN_V41[..], &["--ple", &table]].concat(), &apart.path);
    assert!(done, "{errors}");
    assert_eq!(other, plan);
    let (done, listing, errors) = run(&["inspect-checkpoint", "--ple", &table], &apart.path);
    assert!(done, "{errors}");
    assert!(listing.contains("type=Q5_K"), "{listing}");
}

#[test]
fn a_missing_or_wrong_v41_table_is_named() {
    let apart = v41(TablePlace::Apart);
    let (done, _, errors) = run(&PLAN_V41, &apart.path);
    assert!(!done);
    assert!(errors.contains("tiny-00004-of-00004.gguf"), "{errors}");

    let absent = apart.root().join("absent.gguf_file");
    let absent = absent.to_string_lossy();
    let (done, _, errors) = run(&[&PLAN_V41[..], &["--ple", &absent]].concat(), &apart.path);
    assert!(!done);
    assert!(errors.contains("absent.gguf_file"), "{errors}");

    // A part of the model itself is not a table file.
    let part = apart.root().join("tiny-00002-of-00004.gguf");
    let part = part.to_string_lossy();
    let (done, _, errors) = run(&[&PLAN_V41[..], &["--ple", &part]].concat(), &apart.path);
    assert!(!done);
    assert!(errors.contains("tiny-00002-of-00004.gguf"), "{errors}");
}

#[test]
fn only_v41_files_take_a_separate_table() {
    let tiny = adapter_tiny(5).as_gguf(DenseStorage::Bf16, 1);
    let table = tiny.path.to_string_lossy().into_owned();
    let (done, _, errors) = run(
        &["plan", "--model", "deepseek", "--ple", &table],
        &tiny.path,
    );
    assert!(!done);
    assert!(errors.contains("--ple"), "{errors}");
}

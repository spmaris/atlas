//! Qwen4 sequence reuse and chunked prompts on ROCm equal a fresh token-by-token
//! run (ignored: needs ROCm).

use atlas_backend_rocm::RocmDeviceMemory;
use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_core::Summation;
use atlas_models::{ModelAdapter, qwen4::Qwen4Adapter, qwen4::Qwen4Config};
use atlas_runtime::{
    ActivationStoreCapacity, DeviceStoreCapacity, HostStoreCapacity, KvCacheStoreCapacity, Runtime,
    RuntimeDeviceCapacity,
};
use atlas_testkit::ok;
use atlas_testkit::qwen4_fixture::{
    tiny_config_json, write_packed_qwen4_checkpoint, write_qwen4_checkpoint,
};

use super::qwen4_profile::device;
#[path = "../runtime/qwen4_reuse_cases.rs"]
pub(super) mod cases;
use cases::{Next, check, check_chunks};

const BIG: u64 = 1 << 26;

pub(super) fn checkpoint(packed: bool) -> tempfile::TempDir {
    let directory = ok(tempfile::tempdir());
    let mut json = tiny_config_json();
    if packed {
        json["text_config"]["hidden_size"] = serde_json::json!(32);
        json["text_config"]["moe_intermediate_size"] = serde_json::json!(16);
        json["text_config"]["shared_expert_intermediate_size"] = serde_json::json!(16);
        ok(write_packed_qwen4_checkpoint(directory.path(), &json));
    } else {
        ok(write_qwen4_checkpoint(directory.path(), &json));
    }
    directory
}

pub(super) fn runtime(root: &std::path::Path, summation: Summation) -> Runtime<RocmDeviceMemory> {
    runtime_with_kv(root, summation, 1 << 20)
}

/// `runtime` with a KV store of `kv_bytes`.
pub(super) fn runtime_with_kv(
    root: &std::path::Path,
    summation: Summation,
    kv_bytes: u64,
) -> Runtime<RocmDeviceMemory> {
    let config: Qwen4Config = ok(serde_json::from_slice(&ok(std::fs::read(
        root.join("config.json"),
    ))));
    let checkpoint = ok(CheckpointIndex::open(CheckpointSource::Manifest(
        root.join("model.safetensors.index.json"),
    )));
    let plan = ok(Qwen4Adapter.build_plan(&config, &checkpoint));
    let capacity = ok(ok(RuntimeDeviceCapacity::new(
        DeviceStoreCapacity::new(BIG),
        ActivationStoreCapacity::new(0),
    ))
    .with_kv_caches(KvCacheStoreCapacity::new(kv_bytes)));
    let memory = ok(RocmDeviceMemory::open(device()));
    let rt = ok(Runtime::new(
        plan,
        checkpoint,
        HostStoreCapacity::new(BIG),
        capacity,
        memory,
    ));
    ok(rt.with_summation(summation))
}

#[test]
#[ignore = "needs ROCm"]
fn rocm_every_reuse_case_equals_a_fresh_run() {
    let directory = checkpoint(false);
    let make = || runtime(directory.path(), Summation::Sequential);
    let turns = [
        Next::Live(3),
        Next::Diverge(2),
        Next::Unrelated(4),
        Next::Live(2),
        Next::Dropped(1),
    ];
    assert_eq!(check(&make, 6, 5, &turns), [0, 10, 14, 0, 9, 0]);
}

#[test]
#[ignore = "needs ROCm"]
fn rocm_marks_inside_a_group_and_past_the_indexer_budget_equal_a_fresh_run() {
    let directory = checkpoint(false);
    let make = || runtime(directory.path(), Summation::Sequential);
    let turns = [Next::Diverge(5), Next::Live(3)];
    assert_eq!(check(&make, 30, 6, &turns), [0, 30, 41]);
    assert_eq!(check(&make, 37, 4, &[Next::Diverge(6)]), [0, 37]);
}

#[test]
#[ignore = "needs ROCm"]
fn rocm_packed_reuse_equals_a_fresh_run() {
    let directory = checkpoint(true);
    let turns = [Next::Live(2), Next::Diverge(3), Next::Unrelated(2)];
    for summation in [Summation::Sequential, Summation::Parallel] {
        let make = || runtime(directory.path(), summation);
        assert_eq!(check(&make, 33, 4, &turns), [0, 36, 39, 0]);
    }
}

#[test]
#[ignore = "needs ROCm"]
fn rocm_a_reset_over_stale_rows_past_the_indexer_budget_equals_a_fresh_run() {
    let directory = checkpoint(false);
    let make = || runtime(directory.path(), Summation::Sequential);
    assert_eq!(check(&make, 40, 4, &[Next::Stale(36)]), [0, 0]);
}

#[test]
#[ignore = "needs ROCm"]
fn rocm_chunked_prompts_past_the_indexer_budget_equal_token_by_token() {
    let directory = checkpoint(false);
    let make = || runtime(directory.path(), Summation::Sequential);
    check_chunks(&make, 40, 4, &[1, 2, 3, 8, 64]);
}

#[test]
#[ignore = "needs ROCm"]
fn rocm_packed_chunked_prompts_equal_token_by_token_in_both_summations() {
    let directory = checkpoint(true);
    for summation in [Summation::Sequential, Summation::Parallel] {
        let make = || runtime(directory.path(), summation);
        check_chunks(&make, 37, 3, &[1, 2, 3, 8, 64]);
    }
}

#[test]
#[ignore = "needs ROCm"]
fn rocm_chunked_prompts_with_reuse_landing_mid_chunk_equal_token_by_token() {
    let directory = checkpoint(false);
    let turns = [Next::Live(3), Next::Diverge(5), Next::Unrelated(4)];
    for chunk in [3, 8] {
        let make = || runtime(directory.path(), Summation::Sequential).with_prompt_chunk(chunk);
        assert_eq!(check(&make, 30, 6, &turns), [0, 35, 39, 0]);
    }
}

#[test]
#[ignore = "needs ROCm"]
fn rocm_chunked_attention_past_the_budget_feeds_the_later_layers_as_token_by_token() {
    // Attention before the recurrent layers, so a chunk row's result reaches the state.
    let directory = ok(tempfile::tempdir());
    let mut json = tiny_config_json();
    json["text_config"]["layer_types"] = serde_json::json!([
        "full_attention",
        "linear_attention",
        "linear_attention",
        "full_attention"
    ]);
    ok(write_qwen4_checkpoint(directory.path(), &json));
    let make = || runtime(directory.path(), Summation::Sequential);
    check_chunks(&make, 40, 4, &[1, 2, 3, 8, 64]);
}

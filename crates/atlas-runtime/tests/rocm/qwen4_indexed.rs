//! Qwen4 past the indexer budget on ROCm: logits bit-equal to the oracle (ignored: needs ROCm).

use atlas_backend_rocm::RocmDeviceMemory;
use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_core::{Summation, TokenId, TokenPosition};
use atlas_models::{ModelAdapter, qwen4::Qwen4Adapter, qwen4::Qwen4Config};
use atlas_oracle::qwen4::{Precision, Qwen4Model, Summation as OracleSummation};
use atlas_runtime::{
    ActivationStoreCapacity, DeviceStoreCapacity, HostStoreCapacity, KvCacheStoreCapacity, Runtime,
    RuntimeDeviceCapacity, select_next_token,
};
use atlas_testkit::ok;
use atlas_testkit::qwen4_fixture::{
    tiny_config_json, write_packed_qwen4_checkpoint, write_qwen4_checkpoint,
};

use super::qwen4_profile::device;

const PROMPT: [u64; 6] = [3, 7, 1, 12, 5, 9];
const ROWS: u64 = 40;
const BIG: u64 = 1 << 26;

fn run(packed: bool, summation: Summation, order: OracleSummation) {
    let directory = ok(tempfile::tempdir());
    let root = directory.path();
    let mut json = tiny_config_json();
    if packed {
        json["text_config"]["hidden_size"] = serde_json::json!(32);
        json["text_config"]["moe_intermediate_size"] = serde_json::json!(16);
        json["text_config"]["shared_expert_intermediate_size"] = serde_json::json!(16);
        ok(write_packed_qwen4_checkpoint(root, &json));
    } else {
        ok(write_qwen4_checkpoint(root, &json));
    }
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
    .with_kv_caches(KvCacheStoreCapacity::new(1 << 20)));
    let memory = ok(RocmDeviceMemory::open(device()));
    let rt = ok(Runtime::new(
        plan,
        checkpoint,
        HostStoreCapacity::new(BIG),
        capacity,
        memory,
    ));
    let mut rt = ok(rt.with_summation(summation));
    let oracle = ok(Qwen4Model::open_with(root, Precision::Bf16, order));
    let mut oracle_state = oracle.new_state();
    let mut state = ok(rt.new_qwen4_state(ROWS));
    let mut input = TokenId::new(PROMPT[0]);
    for position in 0..ROWS {
        if let Some(id) = PROMPT.get(position as usize) {
            input = TokenId::new(*id);
        }
        let logits = ok(rt.run_qwen4_token(input, TokenPosition::new(position), &mut state));
        let expected = ok(oracle.step(&mut oracle_state, input.value() as u32, false)).logits;
        let first = logits
            .iter()
            .zip(&expected)
            .position(|(a, b)| a.to_bits() != b.to_bits());
        assert_eq!(first, None, "position {position}: first logit bit mismatch");
        input = ok(select_next_token(&logits));
    }
    ok(rt.release_qwen4_state(state));
}

#[test]
#[ignore = "needs ROCm"]
fn rocm_indexed_logits_equal_the_oracle_past_the_budget() {
    run(false, Summation::Sequential, OracleSummation::Sequential);
}

#[test]
#[ignore = "needs ROCm"]
fn rocm_packed_indexed_logits_equal_the_oracle_past_the_budget() {
    run(true, Summation::Sequential, OracleSummation::Sequential);
}

#[test]
#[ignore = "needs ROCm"]
fn rocm_packed_parallel_indexed_logits_equal_the_oracle_past_the_budget() {
    run(true, Summation::Parallel, OracleSummation::Parallel);
}

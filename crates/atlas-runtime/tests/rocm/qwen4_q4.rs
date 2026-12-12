//! The Qwen4 4-bit expert pack through `Runtime` on ROCm: logits bit-equal to
//! the oracle (which the CPU runtime equals, see `real_qwen4.rs`) at every
//! position of the prompt plus eight greedy tokens. Ignored by default: needs
//! the pack (`ATLAS_QWEN4_Q4_ROOT`, default `models/Qwen4-35B-A3B-OBLITERATED-q4`;
//! the int8 dense variant reads `ATLAS_QWEN4_Q4D8_ROOT`),
//! ROCm and a release build.

use std::path::PathBuf;
use std::time::Instant;

use atlas_backend_rocm::RocmDeviceMemory;
use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_core::{Summation, TokenId, TokenPosition};
use atlas_models::{ModelAdapter, qwen4::Qwen4Adapter, qwen4::Qwen4Config};
use atlas_oracle::qwen4::{Precision, Qwen4Model, Summation as OracleSummation};
use atlas_runtime::{
    ActivationStoreCapacity, DeviceStoreCapacity, EmbeddingSource, HostStoreCapacity,
    KvCacheStoreCapacity, Runtime, RuntimeDeviceCapacity, StageSynchronization,
    WeightEvictionPolicy,
};
use atlas_testkit::ok;

use super::qwen4_profile::{cli_sizing, device, oracle_run};

const PROMPT: [u32; 5] = [760, 6511, 314, 9338, 369];
const GREEDY_STEPS: usize = 8;

fn q4_root() -> PathBuf {
    match std::env::var("ATLAS_QWEN4_Q4_ROOT") {
        Ok(path) => PathBuf::from(path),
        Err(_) => PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../models/Qwen4-35B-A3B-OBLITERATED-q4"),
    }
}

fn q4d8_root() -> PathBuf {
    match std::env::var("ATLAS_QWEN4_Q4D8_ROOT") {
        Ok(path) => PathBuf::from(path),
        Err(_) => PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../models/Qwen4-35B-A3B-OBLITERATED-q4d8"),
    }
}

fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0;
    for (index, value) in logits.iter().enumerate() {
        if *value > logits[best] {
            best = index;
        }
    }
    best as u32
}

/// `qwen4_profile::oracle_run` with the oracle in the parallel summation order: the consumed token per position
/// (the prompt, then the oracle's own greedy continuation) and the logits after it.
fn parallel_oracle_run(root: &std::path::Path) -> (Vec<u32>, Vec<Vec<f32>>) {
    let model = ok(Qwen4Model::open_with(
        root,
        Precision::Bf16,
        OracleSummation::Parallel,
    ));
    let mut state = model.new_state();
    let (mut tokens, mut all, mut next) = (Vec::new(), Vec::new(), 0);
    for step in 0..PROMPT.len() + GREEDY_STEPS - 1 {
        let token = PROMPT.get(step).copied().unwrap_or(next);
        let out = ok(model.step(&mut state, token, false));
        next = argmax(&out.logits);
        tokens.push(token);
        all.push(out.logits);
    }
    (tokens, all)
}

#[test]
#[ignore = "requires ROCm and the Qwen4 q4 pack (ATLAS_QWEN4_Q4_ROOT); run in release with --nocapture"]
fn qwen4_rocm_q4_pack_logits_equal_the_oracle_bit_for_bit() {
    let root = q4_root();
    let (tokens, expected, _) = oracle_run(&root);
    check_rocm_logits(&root, &tokens, &expected, Summation::Sequential);
}

#[test]
#[ignore = "requires ROCm and the Qwen4 q4 pack (ATLAS_QWEN4_Q4_ROOT); run in release with --nocapture"]
fn qwen4_rocm_q4_pack_parallel_sum_logits_equal_the_oracle() {
    let root = q4_root();
    let (tokens, expected) = parallel_oracle_run(&root);
    check_rocm_logits(&root, &tokens, &expected, Summation::Parallel);
}

#[test]
#[ignore = "requires ROCm and the Qwen4 q4d8 pack (ATLAS_QWEN4_Q4D8_ROOT); run in release with --nocapture"]
fn qwen4_rocm_q4d8_pack_logits_equal_the_oracle_bit_for_bit() {
    let root = q4d8_root();
    let (tokens, expected, _) = oracle_run(&root);
    check_rocm_logits(&root, &tokens, &expected, Summation::Sequential);
}

#[test]
#[ignore = "requires ROCm and the Qwen4 q4d8 pack (ATLAS_QWEN4_Q4D8_ROOT); run in release with --nocapture"]
fn qwen4_rocm_q4d8_pack_parallel_sum_logits_equal_the_oracle() {
    let root = q4d8_root();
    let (tokens, expected) = parallel_oracle_run(&root);
    check_rocm_logits(&root, &tokens, &expected, Summation::Parallel);
}

fn check_rocm_logits(
    root: &std::path::Path,
    tokens: &[u32],
    expected: &[Vec<f32>],
    summation: Summation,
) {
    let config_bytes = ok(std::fs::read(root.join("config.json")));
    let config: Qwen4Config = ok(serde_json::from_slice(&config_bytes));
    let checkpoint = ok(CheckpointIndex::open(CheckpointSource::Manifest(
        root.join("model.safetensors.index.json"),
    )));
    let plan = ok(Qwen4Adapter.build_plan(&config, &checkpoint));
    let device = device();
    let sizing = cli_sizing(&plan, &device);
    let capacity = ok(RuntimeDeviceCapacity::new(
        DeviceStoreCapacity::new(sizing.device_weights),
        ActivationStoreCapacity::new(sizing.activation),
    ));
    let capacity = ok(capacity.with_kv_caches(KvCacheStoreCapacity::new(sizing.kv)));
    let runtime = ok(Runtime::new(
        plan,
        checkpoint,
        HostStoreCapacity::new(sizing.host),
        capacity,
        ok(RocmDeviceMemory::open(device)),
    ));
    let mut runtime = ok(runtime.with_summation(summation))
        .with_weight_eviction(WeightEvictionPolicy::DecayedFrequency)
        .with_embedding_source(EmbeddingSource::CheckpointRow)
        .with_stage_synchronization(StageSynchronization::Deferred {
            experts: true,
            rest: true,
        });
    ok(runtime.preload_required_weights());
    let mut state = ok(runtime.new_qwen4_state(tokens.len() as u64));
    for (position, token) in tokens.iter().enumerate() {
        let started = Instant::now();
        let logits = ok(runtime.run_qwen4_token(
            TokenId::new(u64::from(*token)),
            TokenPosition::new(position as u64),
            &mut state,
        ));
        println!("position {position}: {:?}", started.elapsed());
        assert_eq!(
            logits.len(),
            expected[position].len(),
            "position {position} width"
        );
        let first = logits
            .iter()
            .zip(&expected[position])
            .position(|(a, b)| a.to_bits() != b.to_bits());
        assert_eq!(first, None, "position {position}: first logit bit mismatch");
    }
    ok(runtime.release_qwen4_state(state));
}

//! Real-checkpoint Qwen4 tokens through `Runtime` on the CPU reference backend,
//! logits bit-equal to the oracle (`Precision::Bf16`) at every position: five
//! prompt tokens fed one by one, then eight greedy steps. Ignored by default;
//! needs a Qwen4 checkpoint (`ATLAS_QWEN4_ROOT`, default
//! `models/Qwen4-35B-A3B-OBLITERATED`), or for the pack test the 4-bit pack
//! (`ATLAS_QWEN4_Q4_ROOT`, default `models/Qwen4-35B-A3B-OBLITERATED-q4`), or the same pack
//! with int8 dense matrices (`ATLAS_QWEN4_Q4D8_ROOT`, default
//! `models/Qwen4-35B-A3B-OBLITERATED-q4d8`). Run in release with
//! `/usr/bin/time -v` for the peak resident set.

#![allow(
    clippy::question_mark,
    reason = "Atlas requires explicit match-based Result propagation at subsystem boundaries"
)]

use std::path::PathBuf;
use std::time::Instant;

use atlas_backend_cpu::ReferenceDeviceMemory;
use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_core::Summation;
use atlas_core::{TokenId, TokenPosition};
use atlas_models::{ModelAdapter, qwen4::Qwen4Adapter, qwen4::Qwen4Config};
use atlas_oracle::qwen4::{Precision, Qwen4Model, Summation as OracleSummation};
use atlas_runtime::{
    ActivationStoreCapacity, DeviceStoreCapacity, HostStoreCapacity, Runtime,
    RuntimeDeviceCapacity, WeightEvictionPolicy, select_next_token,
};
use atlas_testkit::ok;

const PROMPT: [u32; 5] = [760, 6511, 314, 9338, 369];
const GREEDY_STEPS: usize = 8;
const HOST_BYTES: u64 = 8 << 30;
const DEVICE_BYTES: u64 = 20 << 30;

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

fn root() -> PathBuf {
    match std::env::var("ATLAS_QWEN4_ROOT") {
        Ok(path) => PathBuf::from(path),
        Err(_) => {
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/Qwen4-35B-A3B-OBLITERATED")
        }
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

/// Teacher-forced prompt then greedy continuation from the oracle: the
/// consumed token per position and the logits after it.
fn oracle_run(root: &std::path::Path, summation: OracleSummation) -> (Vec<u32>, Vec<Vec<f32>>) {
    let model = ok(Qwen4Model::open_with(root, Precision::Bf16, summation));
    let mut state = model.new_state();
    let mut tokens = Vec::new();
    let mut all = Vec::new();
    let mut next = 0;
    for step in 0..PROMPT.len() + GREEDY_STEPS {
        let token = match PROMPT.get(step) {
            Some(token) => *token,
            None => next,
        };
        let out = ok(model.step(&mut state, token, false));
        next = argmax(&out.logits);
        tokens.push(token);
        all.push(out.logits);
    }
    (tokens, all)
}

fn real_qwen4_tokens_match_oracle(root: PathBuf, summation: Summation) {
    let oracle_summation = match summation {
        Summation::Sequential => OracleSummation::Sequential,
        Summation::Parallel => OracleSummation::Parallel,
    };
    let (tokens, expected) = oracle_run(&root, oracle_summation);
    let config_bytes = ok(std::fs::read(root.join("config.json")));
    let config: Qwen4Config = ok(serde_json::from_slice(&config_bytes));
    let checkpoint = ok(CheckpointIndex::open(CheckpointSource::Manifest(
        root.join("model.safetensors.index.json"),
    )));
    let plan = ok(Qwen4Adapter.build_plan(&config, &checkpoint));
    let capacity = ok(RuntimeDeviceCapacity::new(
        DeviceStoreCapacity::new(DEVICE_BYTES),
        ActivationStoreCapacity::new(0),
    ));
    let runtime = ok(Runtime::new(
        plan,
        checkpoint,
        HostStoreCapacity::new(HOST_BYTES),
        capacity,
        ReferenceDeviceMemory::with_reported_capacity(DEVICE_BYTES + (4 << 30)),
    ))
    .with_weight_eviction(WeightEvictionPolicy::DecayedFrequency);
    let mut runtime = ok(runtime.with_summation(summation));
    let mut state = ok(runtime.new_qwen4_state(tokens.len() as u64));
    println!("state_bytes={}", state.state_bytes());
    let mut seconds = Vec::new();
    for (position, token) in tokens.iter().enumerate() {
        let started = Instant::now();
        let logits = ok(runtime.run_qwen4_token(
            TokenId::new(u64::from(*token)),
            TokenPosition::new(position as u64),
            &mut state,
        ));
        seconds.push(started.elapsed().as_secs_f32());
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
        if position + 1 >= PROMPT.len() {
            let chosen = ok(select_next_token(&logits));
            println!("position {position} next token {}", chosen.value());
        }
    }
    println!(
        "seconds per token: {:?}; mean {:.2}",
        seconds,
        seconds.iter().sum::<f32>() / seconds.len() as f32
    );
    let reserved = ok(atlas_runtime::generation_state_bytes(
        runtime.plan(),
        tokens.len() as u64,
    ));
    println!(
        "scratch_bytes={} reserved_state_bytes={reserved}",
        state.state_bytes() - reserved
    );
    ok(runtime.release_qwen4_state(state));
}

#[test]
#[ignore = "requires ATLAS_QWEN4_ROOT (local Qwen4 checkpoint); run in release"]
fn qwen4_runtime_tokens_match_oracle_bit_exact() {
    real_qwen4_tokens_match_oracle(root(), Summation::Sequential);
}

#[test]
#[ignore = "requires the Qwen4 q4 pack (ATLAS_QWEN4_Q4_ROOT, default models/Qwen4-35B-A3B-OBLITERATED-q4); run in release"]
fn qwen4_runtime_tokens_match_oracle_bit_exact_on_the_q4_pack() {
    real_qwen4_tokens_match_oracle(q4_root(), Summation::Sequential);
}

#[test]
#[ignore = "requires the Qwen4 q4 pack (ATLAS_QWEN4_Q4_ROOT, default models/Qwen4-35B-A3B-OBLITERATED-q4); run in release"]
fn qwen4_runtime_tokens_match_oracle_bit_exact_on_the_q4_pack_parallel_sum() {
    real_qwen4_tokens_match_oracle(q4_root(), Summation::Parallel);
}

#[test]
#[ignore = "requires the Qwen4 q4d8 pack (ATLAS_QWEN4_Q4D8_ROOT, default models/Qwen4-35B-A3B-OBLITERATED-q4d8); run in release"]
fn qwen4_runtime_tokens_match_oracle_bit_exact_on_the_q4d8_pack() {
    real_qwen4_tokens_match_oracle(q4d8_root(), Summation::Sequential);
}

#[test]
#[ignore = "requires the Qwen4 q4d8 pack (ATLAS_QWEN4_Q4D8_ROOT, default models/Qwen4-35B-A3B-OBLITERATED-q4d8); run in release"]
fn qwen4_runtime_tokens_match_oracle_bit_exact_on_the_q4d8_pack_parallel_sum() {
    real_qwen4_tokens_match_oracle(q4d8_root(), Summation::Parallel);
}

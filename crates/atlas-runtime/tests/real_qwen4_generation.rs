//! Real-checkpoint Qwen4 through the public generation API on the CPU
//! reference backend: greedy tokens equal the ones `run_qwen4_token` selects
//! when driven by hand. Ignored by default; needs `ATLAS_QWEN4_ROOT`
//! (default `models/Qwen4-35B-A3B-OBLITERATED`); run in release.

use std::path::PathBuf;

use atlas_backend_cpu::ReferenceDeviceMemory;
use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_core::{ExecutionTraceId, TokenId, TokenPosition};
use atlas_models::{ModelAdapter, qwen4::Qwen4Adapter, qwen4::Qwen4Config};
use atlas_runtime::{
    ActivationStoreCapacity, DeviceStoreCapacity, GenerationRequest, GenerationStopReason,
    HostStoreCapacity, KvCacheStoreCapacity, Runtime, RuntimeDeviceCapacity, WeightEvictionPolicy,
    select_next_token,
};
use atlas_testkit::ok;

const PROMPT: [u64; 5] = [760, 6511, 314, 9338, 369];
const NEW_TOKENS: u64 = 8;
const HOST_BYTES: u64 = 8 << 30;
const DEVICE_BYTES: u64 = 20 << 30;
const STATE_BYTES: u64 = 256 << 20;

fn root() -> PathBuf {
    match std::env::var("ATLAS_QWEN4_ROOT") {
        Ok(path) => PathBuf::from(path),
        Err(_) => {
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/Qwen4-35B-A3B-OBLITERATED")
        }
    }
}

#[test]
#[ignore = "requires ATLAS_QWEN4_ROOT (local Qwen4 checkpoint); run in release"]
fn qwen4_generation_matches_run_qwen4_token() {
    let root = root();
    let config_bytes = ok(std::fs::read(root.join("config.json")));
    let config: Qwen4Config = ok(serde_json::from_slice(&config_bytes));
    let checkpoint = ok(CheckpointIndex::open(CheckpointSource::Manifest(
        root.join("model.safetensors.index.json"),
    )));
    let plan = ok(Qwen4Adapter.build_plan(&config, &checkpoint));
    let capacity = ok(ok(RuntimeDeviceCapacity::new(
        DeviceStoreCapacity::new(DEVICE_BYTES),
        ActivationStoreCapacity::new(0),
    ))
    .with_kv_caches(KvCacheStoreCapacity::new(STATE_BYTES)));
    let mut runtime = ok(Runtime::new(
        plan,
        checkpoint,
        HostStoreCapacity::new(HOST_BYTES),
        capacity,
        ReferenceDeviceMemory::with_reported_capacity(DEVICE_BYTES + STATE_BYTES + (4 << 30)),
    ))
    .with_weight_eviction(WeightEvictionPolicy::DecayedFrequency);

    let mut state = ok(runtime.new_qwen4_state(PROMPT.len() as u64 + NEW_TOKENS));
    let mut expected = Vec::new();
    let mut input = TokenId::new(0);
    for position in 0..PROMPT.len() as u64 + NEW_TOKENS - 1 {
        input = match PROMPT.get(position as usize) {
            Some(id) => TokenId::new(*id),
            None => input,
        };
        let logits = ok(runtime.run_qwen4_token(input, TokenPosition::new(position), &mut state));
        input = ok(select_next_token(&logits));
        if position + 1 >= PROMPT.len() as u64 {
            expected.push(input);
        }
    }
    ok(runtime.release_qwen4_state(state));
    println!("expected {expected:?}");

    let request = GenerationRequest::from_prompt(
        ExecutionTraceId::new(0),
        PROMPT.iter().map(|id| TokenId::new(*id)).collect(),
        NEW_TOKENS,
    );
    let outcome = ok(runtime.generate(request));
    println!("generated {:?}", outcome.tokens());
    assert_eq!(outcome.tokens(), expected.as_slice());
    assert_eq!(outcome.stop_reason(), GenerationStopReason::TokenLimit);
    assert_eq!(outcome.prompt_tokens(), PROMPT.len() as u64);
    assert_eq!(runtime.kv_cache_store().resident_ids().len(), 0);
}

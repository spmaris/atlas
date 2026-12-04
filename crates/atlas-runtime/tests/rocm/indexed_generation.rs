#![allow(
    dead_code,
    reason = "shared support files are included whole; this target uses a subset"
)]

use atlas_testkit::deepseek_adapter_fixture as adapter_fixture;
use atlas_testkit::latent_fixture as fixture;

use std::collections::BTreeMap;

use atlas_backend::{DeviceDiscovery, DeviceId, DeviceSelection, select_device};
use atlas_backend_rocm::{RocmBackend, RocmDeviceMemory};
use atlas_core::{
    DynamicBlockFp8Ue8m0Policy, ExecutionTraceId, OutputRounding, QuantizedInputPolicy, TokenId,
};
use atlas_oracle::config::NumericsMode;
use atlas_oracle::sequence::{ForwardSequenceOptions, forward_sequence};
use atlas_runtime::{
    ActivationStoreCapacity, DeviceStoreCapacity, GenerationRequest, HostStoreCapacity,
    KvCacheStoreCapacity, Runtime, RuntimeDeviceCapacity,
};
use fixture::ok;

const SEED: u64 = 0x5eed_adab;
const PROMPT: [u64; 6] = [3, 9, 1, 14, 6, 2];
const GENERATED: u64 = 36;

#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn rocm_indexed_prompt_generation_matches_the_oracle() {
    compare(None, NumericsMode::F32);
}

#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn rocm_indexed_prompt_generation_matches_the_oracle_under_upstream_qat() {
    let policy = ok(DynamicBlockFp8Ue8m0Policy::new(
        128,
        64,
        OutputRounding::Bf16,
    ));
    compare(
        Some(QuantizedInputPolicy::DynamicBlockFp8Ue8m0(policy)),
        NumericsMode::UpstreamQat,
    );
}

fn compare(policy: Option<QuantizedInputPolicy>, numerics: NumericsMode) {
    let ordinal = std::env::var("ATLAS_ROCM_TEST_ORDINAL")
        .map(|s| ok(s.parse()))
        .unwrap_or(0);
    let device = ok(select_device(
        &ok(RocmBackend::new().enumerate_devices()),
        DeviceSelection::Exact(DeviceId::new(atlas_backend_rocm::ROCM_BACKEND, ordinal)),
    ));
    let t = adapter_fixture::adapter_tiny(SEED);
    let index = t.index();
    let mut plan = t.plan(&index);
    if let Some(policy) = policy {
        plan = plan.with_quantized_input_policy(policy);
    }
    let capacity = ok(ok(RuntimeDeviceCapacity::new(
        DeviceStoreCapacity::new(1 << 26),
        ActivationStoreCapacity::new(1 << 20),
    ))
    .with_kv_caches(KvCacheStoreCapacity::new(1 << 20)));
    let mut runtime = ok(Runtime::new(
        plan,
        index,
        HostStoreCapacity::new(1 << 26),
        capacity,
        ok(RocmDeviceMemory::open(device)),
    ));
    let gpu = ok(runtime.generate(GenerationRequest::from_prompt(
        ExecutionTraceId::new(6350),
        PROMPT.iter().copied().map(TokenId::new).collect(),
        GENERATED,
    )));
    assert_eq!(gpu.prompt_tokens(), PROMPT.len() as u64);
    let mut fed: Vec<u32> = PROMPT.iter().map(|token| *token as u32).collect();
    fed.extend(
        gpu.tokens()[..GENERATED as usize - 1]
            .iter()
            .map(|token| token.value() as u32),
    );
    let expected = ok(forward_sequence(
        &t.oracle,
        &t.args,
        &ForwardSequenceOptions {
            tokens: fed,
            layers: t.args.n_layers,
            numerics,
            pin_routing: BTreeMap::new(),
        },
    ));
    for (p, step) in gpu.steps().iter().enumerate() {
        let position = &expected.positions[PROMPT.len() - 1 + p];
        assert_eq!(
            step.selected_token().value(),
            u64::from(position.selected_token),
            "step {p} selected token"
        );
        let (gl, rl) = (
            step.selected_logit(),
            position.logits[position.selected_token as usize],
        );
        let abs = (f64::from(gl) - f64::from(rl)).abs();
        assert!(
            abs <= 1e-5 * (1.0 + f64::from(rl.abs())),
            "step {p}: rocm {gl} vs oracle {rl}"
        );
    }
}

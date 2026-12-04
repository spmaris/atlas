#![allow(
    dead_code,
    reason = "shared support files are included whole; this target uses a subset"
)]

use atlas_backend::{DeviceDiscovery, DeviceId, DeviceSelection, select_device};
use atlas_backend_cpu::ReferenceDeviceMemory;
use atlas_backend_rocm::{RocmBackend, RocmDeviceMemory};
use atlas_core::{ExecutionTraceId, TokenId, TokenPosition};
use atlas_models::{
    ModelAdapter,
    synthetic::{SyntheticMoeAdapter, SyntheticMoeConfig},
};
use atlas_runtime::{
    ActivationStoreCapacity, DeviceStoreCapacity, GenerationOutcome, GenerationRequest,
    HostStoreCapacity, KvCacheStoreCapacity, Runtime, RuntimeDeviceCapacity,
};

use atlas_testkit::forward_fixture::*;
use atlas_testkit::ok;
include!("../runtime/support/forward_oracle.rs");

const COUNT: u64 = 5;
const INITIAL: u64 = 3;
const ACTIVATIONS: u64 = 1024;
const KV_BYTES: u64 = COUNT * 2 * 2 * 8 * 4;

macro_rules! run_generation {
    ($name:ident, $memory:ty) => {
        fn $name(memory: $memory) -> (GenerationOutcome, u64, u64) {
            let config = SyntheticMoeConfig::tiny();
            let (_dir, checkpoint, _) = build_synthetic_checkpoint(&config);
            let plan = ok(SyntheticMoeAdapter.build_plan(&config, &checkpoint));
            let capacity = ok(ok(RuntimeDeviceCapacity::new(
                DeviceStoreCapacity::new(65536),
                ActivationStoreCapacity::new(ACTIVATIONS),
            ))
            .with_kv_caches(KvCacheStoreCapacity::new(KV_BYTES)));
            let mut runtime = ok(Runtime::new(
                plan,
                checkpoint,
                HostStoreCapacity::new(65536),
                capacity,
                memory,
            ));
            let outcome = ok(runtime.generate(GenerationRequest::new(
                ExecutionTraceId::new(7301),
                TokenId::new(INITIAL),
                TokenPosition::new(0),
                COUNT,
            )));
            assert_eq!(runtime.kv_cache_store().resident_bytes(), 0);
            assert_eq!(runtime.activation_store().resident_bytes(), 0);
            (
                outcome,
                runtime.kv_cache_store().quarantined_bytes(),
                runtime.activation_store().quarantined_bytes(),
            )
        }
    };
}

run_generation!(run_cpu, ReferenceDeviceMemory);
run_generation!(run_rocm, RocmDeviceMemory);

#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn rocm_generation_matches_the_cpu_runtime_and_the_reference() {
    let ordinal = std::env::var("ATLAS_ROCM_TEST_ORDINAL")
        .map(|s| ok(s.parse()))
        .unwrap_or(0);
    let devices = ok(RocmBackend::new().enumerate_devices());
    let device = ok(select_device(
        &devices,
        DeviceSelection::Exact(DeviceId::new(atlas_backend_rocm::ROCM_BACKEND, ordinal)),
    ));
    let (_d, _c, weights) = build_synthetic_checkpoint(&SyntheticMoeConfig::tiny());
    let mut past = [Vec::new(), Vec::new()];
    let mut input = INITIAL;
    let mut reference = Vec::new();
    for position in 0..COUNT {
        let step = run_independent_cpu_oracle_with_past(&weights, input, position, &mut past);
        let token = step.selected_token.value();
        reference.push((token, step.logits[token as usize]));
        input = token;
    }

    let (cpu, cpu_kv_q, cpu_act_q) = run_cpu(ReferenceDeviceMemory::with_reported_capacity(
        65536 + ACTIVATIONS + KV_BYTES + 4096,
    ));
    let (gpu, gpu_kv_q, gpu_act_q) = run_rocm(ok(RocmDeviceMemory::open(device)));
    assert_eq!((cpu_kv_q, cpu_act_q, gpu_kv_q, gpu_act_q), (0, 0, 0, 0));
    assert_eq!(gpu.steps().len(), COUNT as usize);
    assert_eq!(gpu.tokens(), cpu.tokens());
    assert_eq!(gpu.kv_cache_bytes(), KV_BYTES);
    for (i, ((g, c), (token, logit))) in gpu
        .steps()
        .iter()
        .zip(cpu.steps())
        .zip(&reference)
        .enumerate()
    {
        assert_eq!(g.position(), TokenPosition::new(i as u64));
        assert_eq!(g.selected_token(), TokenId::new(*token), "step {i}");
        assert_eq!(g.selected_token(), c.selected_token());
        assert_eq!(g.kv_committed_rows(), i as u64 + 1);
        for (stage, a, e) in [
            ("cpu runtime", g.selected_logit(), c.selected_logit()),
            ("reference", g.selected_logit(), *logit),
        ] {
            // NaN fails: only a true `<=` passes.
            assert!(
                a.is_finite() && (a - e).abs() <= 1e-4 * (1.0 + e.abs()),
                "step {i} {stage}: {a} vs {e}"
            );
        }
        assert!(!g.summary().failed);
    }
}

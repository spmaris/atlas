#![allow(
    dead_code,
    reason = "shared support files are included whole; this target uses a subset"
)]

use atlas_testkit::deepseek_adapter_fixture as adapter_fixture;
use atlas_testkit::latent_fixture as fixture;

use atlas_backend::{DeviceDiscovery, DeviceId, DeviceSelection, select_device};
use atlas_backend_cpu::ReferenceDeviceMemory;
use atlas_backend_rocm::{RocmBackend, RocmDeviceMemory};
use atlas_core::{ExecutionTraceId, TokenId};
use atlas_runtime::{
    ActivationStoreCapacity, DeviceStoreCapacity, GenerationOutcome, GenerationRequest,
    HostStoreCapacity, KvCacheStoreCapacity, Runtime, RuntimeDeviceCapacity,
};
use fixture::ok;

const SEED: u64 = 0x5eed_adab;
const PROMPT: [u64; 6] = [3, 9, 1, 14, 6, 2];
const GENERATED: u64 = 12;

macro_rules! run_prompt {
    ($name:ident, $memory:ty) => {
        fn $name(t: &adapter_fixture::AdapterTiny, memory: $memory) -> GenerationOutcome {
            let index = t.index();
            let plan = t.plan(&index);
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
                memory,
            ));
            ok(runtime.generate(GenerationRequest::from_prompt(
                ExecutionTraceId::new(6340),
                PROMPT.iter().copied().map(TokenId::new).collect(),
                GENERATED,
            )))
        }
    };
}

run_prompt!(prompt_on_cpu, ReferenceDeviceMemory);
run_prompt!(prompt_on_rocm, RocmDeviceMemory);

#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn rocm_compressor_only_prompt_generation_matches_the_cpu_reference() {
    let ordinal = std::env::var("ATLAS_ROCM_TEST_ORDINAL")
        .map(|s| ok(s.parse()))
        .unwrap_or(0);
    let device = ok(select_device(
        &ok(RocmBackend::new().enumerate_devices()),
        DeviceSelection::Exact(DeviceId::new(atlas_backend_rocm::ROCM_BACKEND, ordinal)),
    ));
    let t = adapter_fixture::adapter_tiny_compressor_only(SEED);
    let cpu = prompt_on_cpu(&t, ReferenceDeviceMemory::with_reported_capacity(1 << 28));
    let gpu = prompt_on_rocm(&t, ok(RocmDeviceMemory::open(device)));
    assert_eq!(gpu.prompt_tokens(), PROMPT.len() as u64);
    assert_eq!(gpu.tokens(), cpu.tokens());
    for (p, (g, c)) in gpu.steps().iter().zip(cpu.steps()).enumerate() {
        let (gl, cl) = (g.selected_logit(), c.selected_logit());
        let abs = (f64::from(gl) - f64::from(cl)).abs();
        assert!(
            abs <= 1e-5 * (1.0 + f64::from(cl.abs())),
            "step {p}: rocm {gl} vs cpu {cl}"
        );
    }
}

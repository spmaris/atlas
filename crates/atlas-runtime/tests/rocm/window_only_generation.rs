#![allow(
    dead_code,
    reason = "shared support files are included whole; this target uses a subset"
)]

use atlas_testkit::deepseek_adapter_fixture as adapter_fixture;
use atlas_testkit::latent_fixture as fixture;

use atlas_backend::{DeviceDiscovery, DeviceId, DeviceSelection, select_device};
use atlas_backend_cpu::ReferenceDeviceMemory;
use atlas_backend_rocm::{RocmBackend, RocmDeviceMemory};
use atlas_core::{ExecutionTraceId, TokenId, TokenPosition};
use atlas_runtime::{
    ActivationStoreCapacity, DeviceStoreCapacity, GenerationOutcome, GenerationRequest,
    HostStoreCapacity, KvCacheStoreCapacity, Runtime, RuntimeDeviceCapacity,
};
use fixture::{ok, ulp_distance};

const SEED: u64 = 0x5eed_adab;
const POSITIONS: u64 = 14;
const INITIAL: u64 = 3;

macro_rules! run_generation {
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
            ok(runtime.generate(GenerationRequest::new(
                ExecutionTraceId::new(6292),
                TokenId::new(INITIAL),
                TokenPosition::new(0),
                POSITIONS,
            )))
        }
    };
}

run_generation!(generate_on_cpu, ReferenceDeviceMemory);
run_generation!(generate_on_rocm, RocmDeviceMemory);

#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn rocm_window_only_generation_matches_the_cpu_reference() {
    let ordinal = std::env::var("ATLAS_ROCM_TEST_ORDINAL")
        .map(|s| ok(s.parse()))
        .unwrap_or(0);
    let device = ok(select_device(
        &ok(RocmBackend::new().enumerate_devices()),
        DeviceSelection::Exact(DeviceId::new(atlas_backend_rocm::ROCM_BACKEND, ordinal)),
    ));
    let t = adapter_fixture::adapter_tiny_window_only(SEED);
    let cpu = generate_on_cpu(&t, ReferenceDeviceMemory::with_reported_capacity(1 << 28));
    let gpu = generate_on_rocm(&t, ok(RocmDeviceMemory::open(device)));
    assert_eq!(gpu.steps().len(), cpu.steps().len());
    let mut bit_mismatches = 0_usize;
    let mut max_ulp = 0_u64;
    for (p, (g, c)) in gpu.steps().iter().zip(cpu.steps()).enumerate() {
        assert_eq!(
            g.selected_token(),
            c.selected_token(),
            "position {p}: selected token differs"
        );
        let (gl, cl) = (g.selected_logit(), c.selected_logit());
        let abs = (f64::from(gl) - f64::from(cl)).abs();
        assert!(
            abs <= 1e-5 * (1.0 + f64::from(cl.abs())),
            "position {p}: rocm {gl} vs cpu {cl}"
        );
        if gl.to_bits() != cl.to_bits() {
            bit_mismatches += 1;
        }
        max_ulp = max_ulp.max(ulp_distance(gl, cl));
        assert_eq!(g.kv_committed_rows(), p as u64 + 1);
    }
    println!(
        "window-only generation: {} positions, selected token equal on all, selected-logit bit_mismatches={bit_mismatches} max_ulp={max_ulp}",
        gpu.steps().len()
    );
}

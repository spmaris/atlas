//! Generation with Engram layers on the device against the CPU reference.

use atlas_backend::{DeviceDiscovery, DeviceId, DeviceSelection, ModelBackend, select_device};
use atlas_backend_cpu::ReferenceDeviceMemory;
use atlas_backend_rocm::{RocmBackend, RocmDeviceMemory};
use atlas_core::{
    DynamicBlockFp8Ue8m0Policy, ExecutionTraceId, OutputRounding, QuantizedInputPolicy, TokenId,
};
use atlas_runtime::{
    ActivationStoreCapacity, DeviceStoreCapacity, GenerationOutcome, GenerationRequest,
    HostStoreCapacity, KvCacheStoreCapacity, Runtime, RuntimeDeviceCapacity,
};
use atlas_testkit::engram_fixture::{CLASS_OF_TOKEN, EngramTiny, engram_tiny};
use atlas_testkit::ok;

const PROMPT: usize = 80;
const GENERATED: u64 = 6;

fn gpu() -> RocmDeviceMemory {
    let ordinal = std::env::var("ATLAS_ROCM_TEST_ORDINAL")
        .map(|s| ok(s.parse()))
        .unwrap_or(0);
    let device = ok(select_device(
        &ok(RocmBackend::new().enumerate_devices()),
        DeviceSelection::Exact(DeviceId::new(atlas_backend_rocm::ROCM_BACKEND, ordinal)),
    ));
    ok(RocmDeviceMemory::open(device))
}

fn cpu() -> ReferenceDeviceMemory {
    ReferenceDeviceMemory::with_reported_capacity(1 << 28)
}

fn prompt() -> Vec<TokenId> {
    (0..PROMPT as u64)
        .map(|at| TokenId::new((at * at + 3 * at / 2 + 5) % 16))
        .collect()
}

/// Reads the prompt at once, or with `stepped` one token at a time.
fn run<B: ModelBackend>(
    tiny: &EngramTiny,
    memory: B,
    policy: Option<QuantizedInputPolicy>,
    stepped: bool,
) -> GenerationOutcome {
    let index = tiny.index();
    let mut plan = tiny.plan(&index);
    if let Some(policy) = policy {
        plan = plan.with_quantized_input_policy(policy);
    }
    let capacity = ok(RuntimeDeviceCapacity::new(
        DeviceStoreCapacity::new(1 << 26),
        ActivationStoreCapacity::new(1 << 20),
    ));
    let runtime = ok(Runtime::new(
        plan,
        index,
        HostStoreCapacity::new(1 << 26),
        ok(capacity.with_kv_caches(KvCacheStoreCapacity::new(1 << 21))),
        memory,
    ));
    let mut runtime = ok(runtime.with_token_classes(CLASS_OF_TOKEN.to_vec()));
    let text = prompt();
    if stepped {
        runtime = runtime.with_sequence_reuse(PROMPT as u64 + GENERATED);
        for length in 1..PROMPT {
            let request = GenerationRequest::from_prompt(
                ExecutionTraceId::new(1),
                text[..length].to_vec(),
                1,
            );
            ok(runtime.generate(request));
        }
    }
    let request = GenerationRequest::from_prompt(ExecutionTraceId::new(1), text, GENERATED)
        .with_logits_digests(true);
    ok(runtime.generate(request))
}

#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn rocm_engram_generation_matches_the_cpu_reference_and_itself() {
    let tiny = engram_tiny(0x5eed_adab);
    let policy = ok(DynamicBlockFp8Ue8m0Policy::new(
        128,
        64,
        OutputRounding::Bf16,
    ));
    let quantized = QuantizedInputPolicy::DynamicBlockFp8Ue8m0(policy);
    for policy in [None, Some(quantized)] {
        let whole = run(&tiny, gpu(), policy, false);
        let stepped = run(&tiny, gpu(), policy, true);
        assert_eq!(whole.steps().len(), GENERATED as usize);
        for (a, b) in whole.steps().iter().zip(stepped.steps()) {
            assert_eq!(a.selected_token(), b.selected_token());
            assert_eq!(a.logits_digest(), b.logits_digest(), "chunk and steps");
        }
        // Rounding every activation to three mantissa bits can turn one unit in
        // the last place into a visible step, so only F32 has a tight bound.
        let reference = run(&tiny, cpu(), policy, false);
        let bound = if policy.is_some() { 2e-2 } else { 1e-5 };
        for (a, b) in whole.steps().iter().zip(reference.steps()) {
            assert_eq!(a.selected_token(), b.selected_token());
            let (x, y) = (a.selected_logit(), b.selected_logit());
            println!("rocm {x} cpu {y}");
            assert!((x - y).abs() <= bound * (1.0 + y.abs()), "rocm {x} cpu {y}");
        }
    }
}

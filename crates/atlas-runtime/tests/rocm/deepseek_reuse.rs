//! DeepSeek prompt reuse on ROCm: each turn of a conversation that keeps its
//! KV caches equals a fresh run of the same prompt, bit for bit, also with
//! every row past the reused prefix filled with NaN.

use atlas_backend::{DeviceDiscovery, DeviceId, DeviceSelection, select_device};
use atlas_backend_rocm::{RocmBackend, RocmDeviceMemory};
use atlas_core::{ExecutionTraceId, TokenId};
use atlas_runtime::{
    ActivationStoreCapacity, DeviceStoreCapacity, GenerationOutcome, GenerationRequest,
    HostStoreCapacity, KvCacheStoreCapacity, Runtime, RuntimeDeviceCapacity,
};
use atlas_testkit::deepseek_adapter_fixture::{AdapterTiny, adapter_tiny};
use atlas_testkit::ok;

const SEED: u64 = 0x5eed_adab;
const CAPACITY: u64 = 64;
const COUNT: u64 = 5;

fn runtime(t: &AdapterTiny) -> Runtime<RocmDeviceMemory> {
    let device = ok(select_device(
        &ok(RocmBackend::new().enumerate_devices()),
        DeviceSelection::Exact(DeviceId::new(atlas_backend_rocm::ROCM_BACKEND, 0)),
    ));
    let index = t.index();
    let plan = t.plan(&index);
    let capacity = ok(ok(RuntimeDeviceCapacity::new(
        DeviceStoreCapacity::new(1 << 26),
        ActivationStoreCapacity::new(1 << 20),
    ))
    .with_kv_caches(KvCacheStoreCapacity::new(1 << 20)));
    ok(Runtime::new(
        plan,
        index,
        HostStoreCapacity::new(1 << 26),
        capacity,
        ok(RocmDeviceMemory::open(device)),
    ))
}

fn generate(runtime: &mut Runtime<RocmDeviceMemory>, prompt: &[u64]) -> GenerationOutcome {
    let prompt = prompt.iter().copied().map(TokenId::new).collect();
    ok(runtime.generate(
        GenerationRequest::from_prompt(ExecutionTraceId::new(7201), prompt, COUNT)
            .with_logits_digests(true),
    ))
}

fn fill(salt: u64, count: u64) -> Vec<u64> {
    (0..count).map(|at| (salt * 7 + at * 5 + 3) % 16).collect()
}

/// Prompts sharing 14, 13 (inside a ratio-4 group), 8 (a group edge) and 0
/// tokens with the tokens the previous turn forwarded.
fn turns(first: &GenerationOutcome) -> Vec<(Vec<u64>, u64)> {
    let base = fill(1, 10);
    let generated: Vec<u64> = first.tokens().iter().map(|t| t.value()).collect();
    let second = [base.clone(), generated, fill(2, 3)].concat();
    let mut third = second[..13].to_vec();
    third.push((second[13] + 1) % 16);
    third.extend(fill(3, 3));
    let mut fourth = third[..8].to_vec();
    fourth.push((third[8] + 1) % 16);
    fourth.extend(fill(4, 4));
    let fifth = vec![(fourth[0] + 1) % 16, 4, 7, 1, 9];
    vec![(second, 14), (third, 13), (fourth, 8), (fifth, 0)]
}

fn assert_same(turn: usize, got: &GenerationOutcome, fresh: &GenerationOutcome) {
    assert_eq!(got.tokens(), fresh.tokens(), "turn {turn}: tokens");
    for (a, b) in got.steps().iter().zip(fresh.steps()) {
        assert_eq!(a.logits_digest(), b.logits_digest(), "turn {turn}: digest");
    }
}

#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn rocm_deepseek_reuse_equals_fresh_runs() {
    let t = adapter_tiny(SEED);
    for poison in [false, true] {
        let mut reusing = runtime(&t).with_sequence_reuse(CAPACITY);
        let mut fresh = runtime(&t);
        let first = generate(&mut reusing, &fill(1, 10));
        assert_same(0, &first, &generate(&mut fresh, &fill(1, 10)));
        for (turn, (prompt, shared)) in turns(&first).into_iter().enumerate() {
            if poison {
                ok(reusing.poison_retained_caches(shared));
            }
            let got = generate(&mut reusing, &prompt);
            assert_eq!(got.reused_prompt_tokens(), shared, "turn {turn}");
            assert_same(turn + 1, &got, &generate(&mut fresh, &prompt));
        }
        ok(reusing.drop_retained_sequence());
        assert_eq!(reusing.kv_cache_store().resident_bytes(), 0);
    }
}

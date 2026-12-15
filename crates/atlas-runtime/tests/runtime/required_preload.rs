use atlas_testkit::deepseek_adapter_fixture as adapter_fixture;
use atlas_testkit::latent_fixture as fixture;

use std::collections::BTreeSet;

use atlas_backend_cpu::ReferenceDeviceMemory;
use atlas_core::{ExecutionTraceId, TokenId, TokenPosition, WeightGroupId, WeightGroupKind};
use atlas_runtime::{
    ActivationStoreCapacity, DeviceStoreCapacity, GenerationOutcome, GenerationRequest,
    HostStoreCapacity, KvCacheStoreCapacity, Runtime, RuntimeDeviceCapacity, WeightEvictionPolicy,
};
use fixture::ok;

const SEED: u64 = 0x5eed_adab;
const INITIAL: u64 = 3;
const AMPLE: u64 = 1 << 26;

fn runtime(
    t: &adapter_fixture::AdapterTiny,
    device: u64,
    host: u64,
    policy: WeightEvictionPolicy,
) -> Runtime<ReferenceDeviceMemory> {
    let index = t.index();
    let plan = t.plan(&index);
    let capacity = ok(ok(RuntimeDeviceCapacity::new(
        DeviceStoreCapacity::new(device),
        ActivationStoreCapacity::new(1 << 20),
    ))
    .with_kv_caches(KvCacheStoreCapacity::new(1 << 20)));
    ok(Runtime::new(
        plan,
        index,
        HostStoreCapacity::new(host),
        capacity,
        ReferenceDeviceMemory::with_reported_capacity(1 << 28),
    ))
    .with_weight_eviction(policy)
}

fn generate(runtime: &mut Runtime<ReferenceDeviceMemory>, positions: u64) -> GenerationOutcome {
    ok(runtime.generate(
        GenerationRequest::new(
            ExecutionTraceId::new(6291),
            TokenId::new(INITIAL),
            TokenPosition::new(0),
            positions,
        )
        .with_logits_digests(true),
    ))
}

fn required_groups(t: &adapter_fixture::AdapterTiny) -> Vec<WeightGroupId> {
    let index = t.index();
    let plan = t.plan(&index);
    let mut seen = BTreeSet::new();
    for operation in plan.operations() {
        seen.extend(operation.required_weight_groups());
    }
    seen.into_iter().collect()
}

fn token_digests(outcome: &GenerationOutcome) -> Vec<(u64, Option<u64>)> {
    outcome
        .steps()
        .iter()
        .map(|step| (step.selected_token().value(), step.logits_digest()))
        .collect()
}

fn residency_matches_a_first_token(policy: WeightEvictionPolicy) {
    let t = adapter_fixture::adapter_tiny(SEED);
    let required = required_groups(&t);
    let mut preloaded = runtime(&t, AMPLE, AMPLE, policy);
    let summary = ok(preloaded.preload_required_weights());
    assert_eq!(summary.groups, required.len() as u64);
    assert!(summary.checkpoint_bytes > 0);
    assert!(summary.h2d_bytes > 0);
    let mut first_token = runtime(&t, AMPLE, AMPLE, policy);
    generate(&mut first_token, 1);
    for group in required {
        assert_eq!(
            preloaded.residency_state(group),
            first_token.residency_state(group),
            "group {group:?}"
        );
    }
    assert_eq!(
        preloaded.host_store().resident_bytes() > 0,
        first_token.host_store().resident_bytes() > 0
    );
}

#[test]
fn preload_leaves_required_groups_as_a_first_token_does_under_refuse() {
    residency_matches_a_first_token(WeightEvictionPolicy::Refuse);
}

#[test]
fn preload_leaves_required_groups_as_a_first_token_does_under_eviction() {
    residency_matches_a_first_token(WeightEvictionPolicy::DecayedFrequency);
}

#[test]
fn generation_after_preload_equals_generation_without_it() {
    let t = adapter_fixture::adapter_tiny(SEED);
    for policy in [
        WeightEvictionPolicy::Refuse,
        WeightEvictionPolicy::DecayedFrequency,
    ] {
        let mut plain = runtime(&t, AMPLE, AMPLE, policy);
        let expected = generate(&mut plain, 6);
        let mut preloaded = runtime(&t, AMPLE, AMPLE, policy);
        ok(preloaded.preload_required_weights());
        let actual = generate(&mut preloaded, 6);
        assert_eq!(actual.tokens(), expected.tokens());
        assert_eq!(token_digests(&actual), token_digests(&expected));
    }
}

#[test]
fn a_second_preload_loads_nothing() {
    let t = adapter_fixture::adapter_tiny(SEED);
    for policy in [
        WeightEvictionPolicy::Refuse,
        WeightEvictionPolicy::DecayedFrequency,
    ] {
        let mut runtime = runtime(&t, AMPLE, AMPLE, policy);
        let first = ok(runtime.preload_required_weights());
        assert!(first.groups > 0);
        let second = ok(runtime.preload_required_weights());
        assert_eq!(second.groups, 0);
        assert_eq!(second.checkpoint_bytes, 0);
        assert_eq!(second.h2d_bytes, 0);
    }
}

#[test]
fn the_first_token_after_preload_reads_only_routed_bytes() {
    let t = adapter_fixture::adapter_tiny(SEED);
    let mut plain = runtime(&t, AMPLE, AMPLE, WeightEvictionPolicy::Refuse);
    let baseline = generate(&mut plain, 1);
    let mut preloaded = runtime(&t, AMPLE, AMPLE, WeightEvictionPolicy::Refuse);
    let summary = ok(preloaded.preload_required_weights());
    let after = generate(&mut preloaded, 1);
    let routed = after.steps()[0].summary().checkpoint_bytes;
    assert!(routed > 0);
    assert!(routed < baseline.steps()[0].summary().checkpoint_bytes);
    assert_eq!(
        summary.checkpoint_bytes + routed,
        baseline.steps()[0].summary().checkpoint_bytes
    );
}

#[test]
fn preload_completes_when_the_host_holds_one_required_group_at_a_time() {
    let t = adapter_fixture::adapter_tiny(SEED);
    let index = t.index();
    let plan = t.plan(&index);
    let experts: Vec<WeightGroupId> = plan
        .weight_groups()
        .filter(|g| matches!(g.kind(), WeightGroupKind::Expert { .. }))
        .map(|g| g.id())
        .collect();
    let top_k = plan
        .operations()
        .iter()
        .filter_map(|o| o.routed_weight_groups())
        .map(|r| r.max_active() as u64)
        .max()
        .unwrap_or(0);
    let policy = WeightEvictionPolicy::DecayedFrequency;
    let mut ample = runtime(&t, AMPLE, AMPLE, policy);
    let expected = generate(&mut ample, 4);
    let size = |id: &WeightGroupId| {
        ample
            .device_store()
            .group(*id)
            .map_or(0, |g| g.allocation_bytes())
    };
    let largest_expert = experts.iter().map(size).max().unwrap_or(0);
    let required = required_groups(&t);
    let largest_required = required.iter().map(size).max().unwrap_or(0);
    let required_total: u64 = required.iter().map(size).sum();
    let device = required_total + top_k * largest_expert;
    let host = top_k * largest_expert + largest_required;
    assert!(largest_required < required_total);
    assert!(
        host < required_total,
        "host {host} required {required_total}"
    );

    let mut tight = runtime(&t, device, host, policy);
    let summary = ok(tight.preload_required_weights());
    assert_eq!(summary.groups, required.len() as u64);
    let actual = generate(&mut tight, 4);
    assert_eq!(actual.tokens(), expected.tokens());
    assert_eq!(token_digests(&actual), token_digests(&expected));
}

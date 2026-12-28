use atlas_testkit::deepseek_adapter_fixture as adapter_fixture;
use atlas_testkit::latent_fixture as fixture;

use std::collections::BTreeMap;

use atlas_backend_cpu::ReferenceDeviceMemory;
use atlas_core::{ExecutionTraceId, TokenId, TokenPosition, WeightGroupKind};
use atlas_oracle::config::NumericsMode;
use atlas_oracle::sequence::{ForwardSequenceOptions, forward_sequence};
use atlas_runtime::{
    ActivationStoreCapacity, DeviceStoreCapacity, GenerationError, GenerationOutcome,
    GenerationRequest, HostStoreCapacity, KvCacheStoreCapacity, Runtime, RuntimeDeviceCapacity,
    RuntimeError, StageSynchronization, WeightEvictionPolicy, host_staging_bytes, logits_digest,
};
use fixture::ok;

const SEED: u64 = 0x5eed_adab;
const POSITIONS: u64 = 8;
const INITIAL: u64 = 3;

struct Run {
    outcome: Result<GenerationOutcome, RuntimeError>,
    device_resident: u64,
    host_resident: u64,
    device_evictions: u64,
    host_evictions: u64,
    non_routed_bytes: u64,
    largest_expert: u64,
    largest_required: u64,
    top_k: u64,
}

fn generate(
    t: &adapter_fixture::AdapterTiny,
    device: u64,
    host: u64,
    policy: WeightEvictionPolicy,
) -> Run {
    let request = GenerationRequest::new(
        ExecutionTraceId::new(6291),
        TokenId::new(INITIAL),
        TokenPosition::new(0),
        POSITIONS,
    );
    let synchronization = StageSynchronization::PerStage;
    generate_request(t, device, host, policy, synchronization, request)
}

fn generate_request(
    t: &adapter_fixture::AdapterTiny,
    device: u64,
    host: u64,
    policy: WeightEvictionPolicy,
    synchronization: StageSynchronization,
    request: GenerationRequest,
) -> Run {
    let index = t.index();
    let plan = t.plan(&index);
    let capacity = ok(ok(RuntimeDeviceCapacity::new(
        DeviceStoreCapacity::new(device),
        ActivationStoreCapacity::new(1 << 20),
    ))
    .with_kv_caches(KvCacheStoreCapacity::new(1 << 20)));
    let experts: Vec<_> = plan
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
    let plan_groups: Vec<_> = plan.weight_groups().map(|g| g.id()).collect();
    let mut runtime: Runtime<ReferenceDeviceMemory> = ok(Runtime::new(
        plan,
        index,
        HostStoreCapacity::new(host),
        capacity,
        ReferenceDeviceMemory::with_reported_capacity(1 << 28),
    ));
    runtime = runtime
        .with_weight_eviction(policy)
        .with_stage_synchronization(synchronization);
    let outcome = runtime.generate(request.with_logits_digests(true));
    let (mut device_evictions, mut host_evictions) = (0, 0);
    if let Ok(done) = &outcome {
        for step in done.steps() {
            device_evictions += step.summary().device_evictions;
            host_evictions += step.summary().host_evictions;
        }
    }
    let expert_bytes: Vec<u64> = experts
        .iter()
        .map(|id| {
            runtime
                .device_store()
                .group(*id)
                .map_or(0, |g| g.allocation_bytes())
        })
        .collect();
    let largest_required = plan_groups
        .iter()
        .filter(|id| !experts.contains(id))
        .map(|id| {
            runtime
                .device_store()
                .group(*id)
                .map_or(0, |g| g.allocation_bytes())
        })
        .max()
        .unwrap_or(0);
    let device_resident = runtime.device_store().resident_bytes();
    let host_resident = runtime.host_store().resident_bytes();
    Run {
        outcome,
        device_resident,
        host_resident,
        device_evictions,
        host_evictions,
        non_routed_bytes: device_resident - expert_bytes.iter().sum::<u64>(),
        largest_expert: expert_bytes.iter().copied().max().unwrap_or(0),
        largest_required,
        top_k,
    }
}

fn assert_oracle(t: &adapter_fixture::AdapterTiny, outcome: &GenerationOutcome) {
    let mut tokens = vec![INITIAL as u32];
    tokens.extend(
        outcome.tokens()[..POSITIONS as usize - 1]
            .iter()
            .map(|t| t.value() as u32),
    );
    let expected = ok(forward_sequence(
        &t.oracle,
        &t.args,
        &ForwardSequenceOptions {
            tokens,
            layers: t.args.n_layers,
            numerics: NumericsMode::F32,
            pin_routing: BTreeMap::new(),
        },
    ));
    for (p, (step, position)) in outcome.steps().iter().zip(&expected.positions).enumerate() {
        assert_eq!(
            step.selected_token().value(),
            u64::from(position.selected_token),
            "position {p}"
        );
        assert_eq!(
            step.logits_digest(),
            Some(logits_digest(&position.logits)),
            "position {p} logits"
        );
    }
}

#[test]
fn lru_generation_under_tight_device_capacity_equals_the_oracle() {
    let t = adapter_fixture::adapter_tiny(SEED);
    let ample = generate(&t, 1 << 26, 1 << 26, WeightEvictionPolicy::Refuse);
    assert_oracle(&t, &ok(ample.outcome));
    assert_eq!(ample.device_evictions, 0);
    let tight_capacity = ample.non_routed_bytes + ample.top_k * ample.largest_expert;
    assert!(tight_capacity < ample.device_resident);

    let refused = generate(&t, tight_capacity, 1 << 26, WeightEvictionPolicy::Refuse);
    match refused.outcome {
        Err(RuntimeError::Generation(error)) => match *error {
            GenerationError::StepFailed { primary, .. } => assert!(matches!(
                *primary,
                RuntimeError::InsufficientDeviceCapacity { .. }
            )),
            other => panic!("unexpected {other:?}"),
        },
        other => panic!("unexpected {:?}", other.err()),
    }

    let tight = generate(
        &t,
        tight_capacity,
        1 << 26,
        WeightEvictionPolicy::LeastRecentlyUsed,
    );
    let outcome = ok(tight.outcome);
    assert_oracle(&t, &outcome);
    assert!(tight.device_evictions > 0);
    assert_eq!(tight.host_evictions, 0);
    assert!(tight.device_resident <= tight_capacity);
}

#[test]
fn decayed_frequency_generation_under_tight_capacity_equals_the_oracle() {
    let t = adapter_fixture::adapter_tiny(SEED);
    let ample = generate(&t, 1 << 26, 1 << 26, WeightEvictionPolicy::Refuse);
    let device = ample.non_routed_bytes + ample.top_k * ample.largest_expert;
    let host = ample.top_k * ample.largest_expert + ample.largest_required;
    assert!(device < ample.device_resident);

    let tight = generate(&t, device, host, WeightEvictionPolicy::DecayedFrequency);
    let outcome = ok(tight.outcome);
    assert_oracle(&t, &outcome);
    assert!(tight.device_evictions > 0);
    assert!(tight.host_evictions > 0);
    assert!(tight.device_resident <= device);
    assert!(tight.host_resident <= host);
}

#[test]
fn lru_generation_under_tight_device_and_host_capacity_equals_the_oracle() {
    let t = adapter_fixture::adapter_tiny(SEED);
    let ample = generate(&t, 1 << 26, 1 << 26, WeightEvictionPolicy::Refuse);
    let device = ample.non_routed_bytes + ample.top_k * ample.largest_expert;
    // Under LRU the host copies of non-routed groups are released after their
    // device transfer, so the host tier needs
    // room for the routed experts only, plus the largest group while it is in flight.
    let host = ample.top_k * ample.largest_expert + ample.largest_required;
    assert!(host < ample.host_resident);

    let tight = generate(&t, device, host, WeightEvictionPolicy::LeastRecentlyUsed);
    let outcome = ok(tight.outcome);
    assert_oracle(&t, &outcome);
    assert!(tight.device_evictions > 0);
    assert!(tight.host_evictions > 0);
    assert!(tight.device_resident <= device);
    assert!(tight.host_resident <= host);
}

#[test]
fn lru_generation_with_exactly_the_staging_bytes_of_host_equals_the_oracle() {
    let t = adapter_fixture::adapter_tiny(SEED);
    let index = t.index();
    let host = ok(host_staging_bytes(&t.plan(&index)));
    let ample = generate(&t, 1 << 26, 1 << 26, WeightEvictionPolicy::Refuse);
    let device = ample.non_routed_bytes + ample.top_k * ample.largest_expert;
    assert!(host < ample.host_resident);

    let tight = generate(&t, device, host, WeightEvictionPolicy::LeastRecentlyUsed);
    let outcome = ok(tight.outcome);
    assert_oracle(&t, &outcome);
    assert!(tight.device_evictions > 0);
    assert!(tight.host_resident <= host);
}

#[test]
fn deferred_waits_under_eviction_change_no_prompt_or_decode_step() {
    let t = adapter_fixture::adapter_tiny(SEED);
    let ample = generate(&t, 1 << 26, 1 << 26, WeightEvictionPolicy::Refuse);
    let device = ample.non_routed_bytes + ample.top_k * ample.largest_expert;
    let run = |synchronization| {
        let prompt = [INITIAL, 7, 1, 12, 5].map(TokenId::new).to_vec();
        let request =
            GenerationRequest::from_prompt(ExecutionTraceId::new(6292), prompt, POSITIONS);
        let run = generate_request(
            &t,
            device,
            1 << 26,
            WeightEvictionPolicy::LeastRecentlyUsed,
            synchronization,
            request,
        );
        assert!(run.device_evictions > 0, "{synchronization:?}");
        ok(run.outcome)
            .steps()
            .iter()
            .map(|step| (step.selected_token(), step.logits_digest()))
            .collect::<Vec<_>>()
    };
    let expected = run(StageSynchronization::PerStage);
    assert_eq!(expected.len(), POSITIONS as usize);
    for (experts, rest) in [(true, true), (true, false), (false, true)] {
        let synchronization = StageSynchronization::Deferred { experts, rest };
        assert_eq!(run(synchronization), expected, "{synchronization:?}");
    }
}

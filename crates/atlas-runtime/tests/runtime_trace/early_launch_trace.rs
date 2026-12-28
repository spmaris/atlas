//! Launching the resident experts first changes no token, victim, read or
//! upload of a run that evicts under `DecayedFrequency`.

use atlas_backend_cpu::ReferenceDeviceMemory;
use atlas_core::{ExecutionTraceId, TokenId};
use atlas_oracle::config::NumericsMode;
use atlas_runtime::{
    ActivationStoreCapacity, DeviceStoreCapacity, GenerationRequest, HostStoreCapacity,
    KvCacheStoreCapacity, Runtime, RuntimeDeviceCapacity, StageSynchronization,
    WeightEvictionPolicy,
};
use atlas_testkit::deepseek_v41_engine_fixture::{EngineTiny, exact_config, with_engram};
use atlas_testkit::deepseek_v41_tiny_fixture::TINY_TOKENS;
use atlas_testkit::ok;

use super::TEST_LOCK;
use super::capture::{Event, capture};

const LENGTH: usize = 100;
const SMALL_HOST: u64 = 1 << 16;
const SMALL_DEVICE: u64 = 10 << 16;
const MOVEMENTS: [&str; 4] = [
    "completed host weight-group load",
    "completed host weight-group eviction",
    "completed device weight-group transfer",
    "completed device weight-group eviction",
];

struct Run {
    steps: Vec<(TokenId, Option<u64>)>,
    /// Loads, uploads and evictions in order, each with its group.
    movements: Vec<(String, String)>,
    /// The routed contributions in the order they were launched.
    launches: Vec<String>,
}

fn field(event: &Event, key: &str) -> String {
    event.get(key).cloned().unwrap_or_default()
}

fn run(tiny: &EngineTiny, experts: bool, lanes: usize) -> Run {
    let capacity = ok(ok(RuntimeDeviceCapacity::new(
        DeviceStoreCapacity::new(SMALL_DEVICE),
        ActivationStoreCapacity::new(1 << 22),
    ))
    .with_kv_caches(KvCacheStoreCapacity::new(1 << 22)));
    let runtime = ok(Runtime::new(
        tiny.plan(NumericsMode::UpstreamQat),
        tiny.index(),
        HostStoreCapacity::new(SMALL_HOST),
        capacity,
        ReferenceDeviceMemory::with_reported_capacity(1 << 28),
    ));
    let mut runtime = ok(runtime.with_token_classes(tiny.token_classes()))
        .with_weight_eviction(WeightEvictionPolicy::DecayedFrequency)
        .with_stage_synchronization(StageSynchronization::Deferred {
            experts,
            rest: true,
        })
        .with_prompt_lanes(lanes);
    let prompt = TINY_TOKENS
        .iter()
        .cycle()
        .take(LENGTH)
        .map(|token| TokenId::new(u64::from(*token)))
        .collect();
    let request = GenerationRequest::from_prompt(ExecutionTraceId::new(50), prompt, 8)
        .with_logits_digests(true);
    let (outcome, events) = capture(|| ok(runtime.generate(request)));
    let movements = events
        .iter()
        .filter(|event| MOVEMENTS.contains(&field(event, "message").as_str()))
        .map(|event| (field(event, "message"), field(event, "group_id")))
        .collect();
    let launches = events
        .iter()
        .filter(|event| field(event, "message") == "expert execution finished")
        .map(|event| field(event, "group_id"))
        .collect();
    Run {
        steps: outcome
            .steps()
            .iter()
            .map(|step| (step.selected_token(), step.logits_digest()))
            .collect(),
        movements,
        launches,
    }
}

#[test]
fn early_launches_keep_every_victim_read_and_upload() {
    let _guard = ok(TEST_LOCK.lock());
    let tiny = EngineTiny::new(with_engram(exact_config()));
    for lanes in [1, 7, 64] {
        let today = run(&tiny, false, lanes);
        let early = run(&tiny, true, lanes);
        assert!(
            today
                .movements
                .iter()
                .any(|(message, _)| message == "completed device weight-group eviction")
        );
        assert_ne!(early.launches, today.launches, "no expert launched early");
        assert_eq!(early.steps, today.steps, "{lanes}");
        assert_eq!(early.movements, today.movements, "{lanes}");
    }
}

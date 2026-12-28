//! Tokens and logits of V4.1 do not depend on the prompt chunk size while
//! experts leave both tiers and are read again during the prompt. The events
//! of the residency changes show that they do.

use std::collections::BTreeSet;

use atlas_backend_cpu::ReferenceDeviceMemory;
use atlas_core::{ExecutionTraceId, TokenId};
use atlas_oracle::config::NumericsMode;
use atlas_runtime::{
    ActivationStoreCapacity, DeviceStoreCapacity, GenerationControl, GenerationObserver,
    GenerationRequest, GenerationStep, HostStoreCapacity, KvCacheStoreCapacity, Runtime,
    RuntimeDeviceCapacity, StageSynchronization, WeightEvictionPolicy,
};
use atlas_testkit::deepseek_v41_engine_fixture::{EngineTiny, exact_config, with_engram};
use atlas_testkit::deepseek_v41_tiny_fixture::TINY_TOKENS;
use atlas_testkit::ok;

use super::TEST_LOCK;
use super::capture::{Event, capture};

/// Long enough that chunks of 1, 64 and 128 positions differ and that each of
/// them walks the layers more than once.
const LENGTH: usize = 200;
/// Holds every weight group.
const AMPLE: u64 = 1 << 26;
/// Little more than the largest group that is not an expert.
const SMALL_HOST: u64 = 1 << 16;
/// The groups that are not experts and only a part of the experts.
const SMALL_DEVICE: u64 = 10 << 16;
const PROMPT_READ: &str = "the whole prompt has been read";

/// Marks the end of the prefill in the events and counts its passes.
#[derive(Default)]
struct Marking {
    passes: usize,
}

impl GenerationObserver for Marking {
    fn generated(&mut self, _step: &GenerationStep) -> GenerationControl {
        GenerationControl::Continue
    }

    fn prompt_token(&mut self, position: u64) -> GenerationControl {
        // The last prompt token is polled after every chunk before it ran.
        if position == LENGTH as u64 - 1 {
            tracing::info!("{PROMPT_READ}");
        }
        GenerationControl::Continue
    }

    fn prompt_layer(&mut self) -> GenerationControl {
        self.passes += 1;
        GenerationControl::Continue
    }
}

struct Run {
    steps: Vec<(TokenId, Option<u64>)>,
    /// Experts read again during the prompt, into the host and the device
    /// store.
    again: [usize; 2],
    passes: usize,
}

/// The experts that left a tier and were brought into it again before the
/// prompt was read.
fn read_again(events: &[Event], experts: &BTreeSet<String>, left: &str, came: &str) -> usize {
    let mut gone = BTreeSet::new();
    let mut again = BTreeSet::new();
    let mut marked = false;
    for event in events {
        let message = event.get("message").map(String::as_str);
        if message == Some(PROMPT_READ) {
            marked = true;
            break;
        }
        let Some(group) = event.get("group_id").filter(|one| experts.contains(*one)) else {
            continue;
        };
        if message == Some(left) {
            gone.insert(group);
        } else if message == Some(came) && gone.contains(group) {
            again.insert(group);
        }
    }
    assert!(marked, "the prompt never ended");
    again.len()
}

fn run(tiny: &EngineTiny, host: u64, device: u64, lanes: usize) -> Run {
    run_as(tiny, host, device, lanes, StageSynchronization::PerStage)
}

fn run_as(
    tiny: &EngineTiny,
    host: u64,
    device: u64,
    lanes: usize,
    synchronization: StageSynchronization,
) -> Run {
    let capacity = ok(ok(RuntimeDeviceCapacity::new(
        DeviceStoreCapacity::new(device),
        ActivationStoreCapacity::new(1 << 22),
    ))
    .with_kv_caches(KvCacheStoreCapacity::new(1 << 22)));
    let runtime = ok(Runtime::new(
        tiny.plan(NumericsMode::UpstreamQat),
        tiny.index(),
        HostStoreCapacity::new(host),
        capacity,
        ReferenceDeviceMemory::with_reported_capacity(1 << 28),
    ));
    let mut runtime = ok(runtime.with_token_classes(tiny.token_classes()))
        .with_weight_eviction(WeightEvictionPolicy::LeastRecentlyUsed)
        .with_stage_synchronization(synchronization)
        .with_prompt_lanes(lanes)
        // Chunks of 128 run their experts once for all rows.
        .with_grouped_prompt_rows(128);
    let experts: BTreeSet<String> = runtime
        .plan()
        .operations()
        .iter()
        .filter_map(|operation| operation.routed_weight_groups())
        .flat_map(|routed| routed.candidates())
        .map(|group| group.value().to_string())
        .collect();
    let tokens = TINY_TOKENS.iter().cycle().take(LENGTH);
    let prompt = tokens
        .map(|token| TokenId::new(u64::from(*token)))
        .collect();
    let request = GenerationRequest::from_prompt(ExecutionTraceId::new(50), prompt, 4)
        .with_logits_digests(true);
    let mut observer = Marking::default();
    let (outcome, events) = capture(|| ok(runtime.generate_observed(request, &mut observer)));
    let shortened = events.iter().any(|event| {
        event.get("message").map(String::as_str)
            == Some("the activation store shortened a prompt chunk")
    });
    assert!(!shortened, "{lanes} positions were not walked together");
    let again = [
        read_again(
            &events,
            &experts,
            "completed host weight-group eviction",
            "completed host weight-group load",
        ),
        read_again(
            &events,
            &experts,
            "completed device weight-group eviction",
            "completed device weight-group transfer",
        ),
    ];
    Run {
        steps: outcome
            .steps()
            .iter()
            .map(|step| (step.selected_token(), step.logits_digest()))
            .collect(),
        again,
        passes: observer.passes,
    }
}

#[test]
fn v41_prompt_chunks_change_nothing_while_experts_are_read_again() {
    let _guard = ok(TEST_LOCK.lock());
    let tiny = EngineTiny::new(with_engram(exact_config()));
    let expected = run(&tiny, AMPLE, AMPLE, 1);
    assert_eq!(expected.steps.len(), 4);
    assert_eq!(expected.again, [0, 0], "ample stores evict nothing");
    let mut passes = Vec::new();
    for lanes in [1, 64, 128] {
        let small = run(&tiny, SMALL_HOST, SMALL_DEVICE, lanes);
        assert!(
            small.again.iter().all(|&experts| experts > 0),
            "{lanes} positions: experts read again, host and device: {:?}",
            small.again
        );
        assert_eq!(small.steps, expected.steps, "{lanes} positions together");
        passes.push(small.passes);
    }
    assert!(
        passes.windows(2).all(|pair| pair[0] > pair[1]),
        "the chunk sizes did not differ: {passes:?}"
    );
}

#[test]
fn v41_deferred_waits_change_nothing_while_experts_are_evicted() {
    let _guard = ok(TEST_LOCK.lock());
    let tiny = EngineTiny::new(with_engram(exact_config()));
    let expected = run(&tiny, SMALL_HOST, SMALL_DEVICE, 1);
    assert!(expected.again.iter().all(|&experts| experts > 0));
    for (experts, rest) in [(true, true), (true, false), (false, true)] {
        let synchronization = StageSynchronization::Deferred { experts, rest };
        for lanes in [1, 64, 128] {
            let actual = run_as(&tiny, SMALL_HOST, SMALL_DEVICE, lanes, synchronization);
            assert!(actual.again.iter().all(|&experts| experts > 0));
            assert_eq!(
                actual.steps, expected.steps,
                "{synchronization:?}, {lanes} positions together"
            );
        }
    }
}

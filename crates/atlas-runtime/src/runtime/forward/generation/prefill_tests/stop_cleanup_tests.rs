//! What a prompt stopped between layers leaves open. Each is closed by the
//! stopped run itself: the next request would hide most of them, so they are
//! looked at before there is one.

use super::*;
use crate::runtime::weight_eviction::Tier;
use crate::{GenerationControl, GenerationObserver, WeightEvictionPolicy};

/// Stops after `at` passes over the layers of a prompt.
struct StopAfter {
    at: usize,
    passes: usize,
}

impl GenerationObserver for StopAfter {
    fn generated(&mut self, _step: &GenerationStep) -> GenerationControl {
        GenerationControl::Continue
    }

    fn prompt_layer(&mut self) -> GenerationControl {
        self.passes += 1;
        match self.passes >= self.at {
            true => GenerationControl::Stop,
            false => GenerationControl::Continue,
        }
    }
}

/// A V4 runtime that defers its waits and use times and reads at most one
/// expert ahead, with the experts of its first routed layer.
fn stoppable() -> (tempfile::TempDir, Rt, Vec<WeightGroupId>) {
    let (dir, runtime) = runtime(Model::DeepSeek, DEFERRED);
    let experts: Vec<WeightGroupId> = runtime
        .plan
        .operations()
        .iter()
        .find_map(|operation| operation.routed_weight_groups())
        .map(|routed| routed.candidates().collect())
        .unwrap_or_default();
    assert!(experts.len() > 4);
    let expert = runtime.weights.expected_groups[&experts[0]].byte_len;
    let runtime = runtime
        .with_weight_eviction(WeightEvictionPolicy::DecayedFrequency)
        .with_read_ahead_bytes(expert)
        .with_prompt_lanes(3)
        .with_grouped_prompt_rows(2);
    (dir, runtime, experts)
}

/// Uses are recorded as they are made again: a decision replayed far ahead of
/// the clock moves the clock one step only, however the deferral is ended
/// afterwards.
fn assert_use_times_closed(runtime: &mut Rt, group: WeightGroupId, at: usize) {
    let before = runtime.weights.decision_clock();
    runtime.weights.set_decision_time(Some(before + 1000));
    runtime.weights.protect_weight_groups([group]);
    runtime.weights.set_decision_time(None);
    runtime.weights.defer_use_times(false);
    let after = runtime.weights.decision_clock();
    assert_eq!(after, before + 1, "stopped after {at}: uses still deferred");
}

/// No read is left to claim, and read-ahead is no longer kept past the end of
/// a routed operation.
fn assert_read_ahead_closed(runtime: &mut Rt, experts: &[WeightGroupId], at: usize) {
    let claim = |runtime: &mut Rt, group| {
        let payloads = &mut runtime.payloads;
        payloads.claim_read_ahead(&runtime.weights, group).len()
    };
    for &group in experts {
        assert_eq!(
            claim(runtime, group),
            0,
            "stopped after {at}: a read is left"
        );
        if runtime.host_store().group(group).is_some() {
            ok(runtime.evict_host_group(group));
        }
    }
    runtime.prefetch_group_payloads(&experts[..1]);
    runtime.payloads.finish_prefetch();
    let kept = claim(runtime, experts[0]);
    assert_eq!(kept, 0, "stopped after {at}: read-ahead retained");
}

#[test]
fn a_prompt_stopped_between_layers_closes_all_it_opened() {
    let prompt: Vec<TokenId> = [3, 7, 1, 5, 2, 9, 4, 8, 6, 11, 13, 2]
        .into_iter()
        .map(TokenId::new)
        .collect();
    let mut stops = 0;
    for at in 1.. {
        let (_dir, mut runtime, experts) = stoppable();
        let request = GenerationRequest::from_prompt(ExecutionTraceId::new(49), prompt.clone(), 2);
        let mut observer = StopAfter { at, passes: 0 };
        let outcome = ok(runtime.generate_observed(request, &mut observer));
        if observer.passes < at {
            break;
        }
        stops += 1;
        assert!(outcome.tokens().is_empty());
        assert!(runtime.read_ahead_peak_bytes() > 0);
        assert!(
            !experts
                .iter()
                .any(|&group| runtime.weights.keeps(Tier::Host, group)),
            "stopped after {at}: experts still kept"
        );
        assert_read_ahead_closed(&mut runtime, &experts, at);
        assert!(
            !runtime.token_deferral_open(),
            "stopped after {at}: waits still deferred"
        );
        let store = runtime.activation_store();
        assert_eq!(store.retiring_bytes(), 0, "stopped after {at}");
        assert_eq!(store.resident_bytes(), 0, "stopped after {at}");
        assert_eq!(store.reserved_bytes(), 0, "stopped after {at}");
        assert_use_times_closed(&mut runtime, experts[0], at);
    }
    assert!(stops > 4, "{stops} stops");
}

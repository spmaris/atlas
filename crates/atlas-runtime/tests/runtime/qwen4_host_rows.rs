//! Attention rows in pinned host memory on the CPU backend: nothing changes with
//! none there, what is held is what is sized, a failure releases everything, and
//! what does not run with them is refused. The digests are in
//! `qwen4_state_digests`.

use atlas_backend::{DeviceMemoryOperation, NumericalPrimitive};
use atlas_backend_cpu::{ReferenceEvent, ReferenceFaultPlan, ReferenceMemoryProbe};
use atlas_runtime::{
    GenerationOutcome, HostAttentionError, RuntimeError, qwen4_attention_layer_count,
    qwen4_host_attention_layers, qwen4_host_rows_bytes, qwen4_streams_bytes_with,
    sequence_reuse_bytes,
};
use atlas_testkit::ok;
use atlas_testkit::qwen4_fixture::tiny_config_json;

use super::qwen4_draft_cases::draft_fixture;
use super::qwen4_parking_cases::{CAPACITY, assert_same, request};
use super::qwen4_synthetic::{BIG, Fixture, Rt, fixture, runtime, unreleased_since};

/// The tiny model with two attention layers, layers 2 and 3.
pub(super) fn two_layers() -> Fixture {
    let mut json = tiny_config_json();
    json["text_config"]["layer_types"] = serde_json::json!([
        "linear_attention",
        "linear_attention",
        "full_attention",
        "full_attention"
    ]);
    fixture(&json)
}

/// A runtime that reuses and parks, with `layers` layers in host memory.
pub(super) fn serving(
    f: &Fixture,
    layers: u64,
    faults: ReferenceFaultPlan,
) -> (Rt, ReferenceMemoryProbe) {
    let (rt, probe) = runtime(&f.root, BIG, faults);
    let rt = rt
        .with_sequence_reuse(CAPACITY)
        .with_conversation_parking(Some(1 << 30));
    (ok(rt.with_host_attention_layers(layers)), probe)
}

pub(super) fn prompt(seed: u64, length: usize) -> Vec<u64> {
    (0..length as u64)
        .map(|at| (seed * 7 + at * 5 + 3) % 15)
        .collect()
}

/// A long conversation, another one, the first gone on with, then a third.
pub(super) fn prompts() -> [Vec<u64>; 4] {
    let first = prompt(1, 33);
    let longer = [&first[..], &[2, 9]].concat();
    [first, prompt(2, 18), longer, prompt(3, 7)]
}

pub(super) fn generate(rt: &mut Rt, ids: &[u64]) -> GenerationOutcome {
    ok(rt.generate(request(ids, 4)))
}

#[test]
fn the_last_layers_of_the_plan_keep_their_rows_in_host_memory() {
    let f = two_layers();
    let (rt, _) = runtime(&f.root, BIG, ReferenceFaultPlan::new());
    let plan = rt.plan();
    assert_eq!(qwen4_attention_layer_count(plan), 2);
    let numbers = |layers| ok(qwen4_host_attention_layers(plan, layers));
    assert_eq!(numbers(0), [0_u32; 0]);
    assert_eq!(numbers(1), [3]);
    assert_eq!(numbers(2), [2, 3]);
    // Keys and values of 2 kv heads of 8 at two bytes.
    let bytes = |rows, layers| ok(qwen4_host_rows_bytes(plan, rows, layers));
    assert_eq!(bytes(64, 0), 0);
    assert_eq!(bytes(64, 1), 64 * 64);
    assert_eq!(bytes(64, 2), 2 * 64 * 64);
    assert!(qwen4_host_rows_bytes(plan, u64::MAX, 1).is_err());
}

#[test]
fn with_no_layer_in_host_memory_the_journal_is_that_of_the_option_never_set() {
    let f = two_layers();
    let journal = |set: bool| -> Vec<ReferenceEvent> {
        let (mut rt, probe) = runtime(&f.root, BIG, ReferenceFaultPlan::new());
        if set {
            rt = ok(rt.with_host_attention_layers(0));
        }
        let mut rt = rt
            .with_sequence_reuse(CAPACITY)
            .with_conversation_parking(Some(1 << 30));
        for ids in prompts() {
            generate(&mut rt, &ids);
        }
        ok(probe.timeline())
    };
    assert_eq!(journal(true), journal(false));
}

#[test]
fn a_state_holds_the_reserved_device_bytes_and_the_sized_host_bytes() {
    let f = two_layers();
    for layers in 0..=2 {
        let (mut rt, _) = serving(&f, layers, ReferenceFaultPlan::new());
        for rows in [4, 8, 64] {
            let host = ok(qwen4_host_rows_bytes(rt.plan(), rows, layers));
            let all = ok(qwen4_streams_bytes_with(rt.plan(), 1, rows, 1));
            let state = ok(rt.new_qwen4_state(rows));
            assert_eq!(state.state_bytes(), all - host, "{layers} of {rows}");
            assert_eq!(state.host_row_bytes(), host, "{layers} of {rows}");
            ok(rt.release_qwen4_state(state));
        }
    }
}

#[test]
fn the_reservation_of_a_retained_state_and_of_a_stream_is_the_device_figure() {
    let f = two_layers();
    let reserved = |layers| {
        let (mut rt, _) = serving(&f, layers, ReferenceFaultPlan::new());
        let held = generate(&mut rt, &prompt(1, 33));
        let retained = rt.kv_cache_store().reserved_bytes();
        ok(rt.drop_retained_sequence());
        let streams = ok(rt.new_qwen4_streams(1, CAPACITY));
        let stream = rt.kv_cache_store().reserved_bytes();
        ok(rt.release_qwen4_streams(streams));
        (retained, stream, held.kv_cache_bytes())
    };
    let (rt, _) = runtime(&f.root, BIG, ReferenceFaultPlan::new());
    let mark = ok(sequence_reuse_bytes(rt.plan()));
    let all = reserved(0);
    for layers in 1..=2 {
        let host = ok(qwen4_host_rows_bytes(rt.plan(), CAPACITY, layers));
        let got = reserved(layers);
        assert_eq!(got, (all.0 - host, all.1 - host, all.2 - host), "{layers}");
        // The reservation is the generation's figure and the mark, whole floats.
        assert_eq!(got.0, (got.2 + mark).next_multiple_of(4));
    }
}

/// What a clean runtime with every row on the device gives for `ids` after the
/// same turns.
pub(super) fn expected(f: &Fixture, turns: &[Vec<u64>]) -> Vec<GenerationOutcome> {
    let (mut rt, _) = serving(f, 0, ReferenceFaultPlan::new());
    turns.iter().map(|ids| generate(&mut rt, ids)).collect()
}

/// The bytes one layer's keys, or values, take for the retained capacity.
pub(super) fn rows_length(f: &Fixture) -> u64 {
    let (rt, _) = runtime(&f.root, BIG, ReferenceFaultPlan::new());
    ok(qwen4_host_rows_bytes(rt.plan(), CAPACITY, 1)) / 2
}

/// Among the events `operation` of the whole journal, the calls (from 1) from
/// journal entry `from` on that touch keys or values.
pub(super) fn row_calls(
    probe: &ReferenceMemoryProbe,
    operation: DeviceMemoryOperation,
    from: usize,
    length: u64,
) -> Vec<u64> {
    let events = ok(probe.events());
    let rows: Vec<_> = events
        .iter()
        .filter(|event| event.operation() == DeviceMemoryOperation::Allocate)
        .filter(|event| event.byte_len() == length)
        .map(|event| event.allocation())
        .collect();
    let mut call = 0;
    let mut calls = Vec::new();
    for (at, event) in events.iter().enumerate() {
        if event.operation() != operation {
            continue;
        }
        call += 1;
        if at >= from
            && (operation == DeviceMemoryOperation::Allocate && event.byte_len() == length
                || operation != DeviceMemoryOperation::Allocate
                    && rows.contains(&event.allocation()))
        {
            calls.push(call);
        }
    }
    calls
}

/// Makes every weight resident, so that no later allocation is a weight's.
pub(super) fn load_weights(rt: &mut Rt) {
    ok(rt.preload_required_weights());
    ok(rt.preload_routed_weights());
}

/// A runtime warmed by one request, with everything per sequence released, and
/// the journal length then: every allocation made after it must be gone at the
/// end.
fn warmed(f: &Fixture, faults: ReferenceFaultPlan) -> (Rt, ReferenceMemoryProbe, usize) {
    let (mut rt, probe) = serving(f, 2, faults);
    load_weights(&mut rt);
    generate(&mut rt, &prompt(4, 33));
    ok(rt.drop_retained_sequence());
    let from = ok(probe.events()).len();
    (rt, probe, from)
}

fn assert_released(rt: &mut Rt, probe: &ReferenceMemoryProbe, from: usize) {
    ok(rt.drop_retained_sequence());
    assert!(unreleased_since(probe, from).is_empty());
    assert_eq!(rt.kv_cache_store().reserved_bytes(), 0);
}

#[test]
fn a_failed_allocation_of_any_layer_releases_what_was_allocated() {
    let f = two_layers();
    let ids = prompt(1, 33);
    let want = expected(&f, std::slice::from_ref(&ids));
    let (mut clean, probe, from) = warmed(&f, ReferenceFaultPlan::new());
    generate(&mut clean, &ids);
    let calls = row_calls(
        &probe,
        DeviceMemoryOperation::Allocate,
        from,
        rows_length(&f),
    );
    // Keys and values of the first layer, then of the second.
    assert_eq!(calls.len(), 4, "{calls:?}");
    for call in calls {
        let faults = ReferenceFaultPlan::new().fail_allocate_on_call(call);
        let (mut rt, probe, from) = warmed(&f, faults);
        assert!(rt.generate(request(&ids, 4)).is_err(), "call {call}");
        assert!(unreleased_since(&probe, from).is_empty(), "call {call}");
        assert_eq!(rt.kv_cache_store().reserved_bytes(), 0);
        assert_same(&generate(&mut rt, &ids), &want[0]);
        assert_released(&mut rt, &probe, from);
    }
}

#[test]
fn a_failed_attention_launch_releases_the_state() {
    let f = two_layers();
    let ids = prompt(1, 33);
    let want = expected(&f, std::slice::from_ref(&ids));
    let mut failed = 0;
    for call in 1..400 {
        let faults = ReferenceFaultPlan::new()
            .fail_numerical_on_call(NumericalPrimitive::GroupedAttention, call);
        let (mut rt, probe) = serving(&f, 2, faults);
        load_weights(&mut rt);
        // Calls that fall into the warming request are of no use here.
        if rt.generate(request(&prompt(4, 33), 4)).is_err() {
            continue;
        }
        ok(rt.drop_retained_sequence());
        let from = ok(probe.events()).len();
        if rt.generate(request(&ids, 4)).is_ok() {
            break;
        }
        failed += 1;
        assert!(unreleased_since(&probe, from).is_empty(), "call {call}");
        assert_eq!(rt.kv_cache_store().reserved_bytes(), 0);
        assert_same(&generate(&mut rt, &ids), &want[0]);
        assert_released(&mut rt, &probe, from);
    }
    // The prompt's chunk and the decode steps, two layers each.
    assert!(failed >= 4, "{failed} launches failed");
}

/// Parks the first conversation for the second and goes on with it, then asks a
/// third; `operation` of the turn `turn` on keys or values fails once. Returns
/// what the third turn reused.
fn fault_at_a_switch(operation: DeviceMemoryOperation, turn: usize) -> u64 {
    let f = two_layers();
    let turns = prompts();
    let want = expected(&f, &turns);
    let (mut clean, probe, from) = warmed(&f, ReferenceFaultPlan::new());
    let mut mark = from;
    for (at, ids) in turns.iter().enumerate().take(turn + 1) {
        if at == turn {
            mark = ok(probe.events()).len();
        }
        generate(&mut clean, ids);
    }
    let length = rows_length(&f);
    let calls = row_calls(&probe, operation, mark, length);
    assert!(!calls.is_empty());
    // The first and the last: keys of the first layer, values of the second.
    let mut reused = None;
    for call in [calls[0], calls[calls.len() - 1]] {
        let faults = match operation {
            DeviceMemoryOperation::CopyToHost => {
                ReferenceFaultPlan::new().fail_copy_to_host_on_call(call)
            }
            _ => ReferenceFaultPlan::new().fail_populate_on_call(call),
        };
        let (mut rt, probe, from) = warmed(&f, faults);
        let mut all = Vec::new();
        for (ids, want) in turns.iter().zip(&want) {
            let got = generate(&mut rt, ids);
            assert_same(&got, want);
            all.push(got.reused_prompt_tokens());
        }
        assert_released(&mut rt, &probe, from);
        reused = Some(all[2]);
    }
    reused.expect("a fault")
}

#[test]
fn a_failed_copy_out_while_parking_reads_the_conversation_again() {
    // The second turn parks the first conversation.
    assert_eq!(fault_at_a_switch(DeviceMemoryOperation::CopyToHost, 1), 0);
}

#[test]
fn a_failed_copy_in_while_returning_reads_the_conversation_again() {
    // The third turn brings the first conversation back.
    let operation = DeviceMemoryOperation::PopulateFromHost;
    assert_eq!(fault_at_a_switch(operation, 2), 0);
}

#[test]
fn the_conversation_is_reused_without_a_fault() {
    let f = two_layers();
    let turns = prompts();
    let want = expected(&f, &turns);
    let (mut rt, probe, from) = warmed(&f, ReferenceFaultPlan::new());
    for (ids, want) in turns.iter().zip(&want) {
        let got = generate(&mut rt, ids);
        assert_same(&got, want);
        assert_eq!(got.reused_prompt_tokens(), want.reused_prompt_tokens());
    }
    assert!(want[2].reused_prompt_tokens() > 0);
    assert_released(&mut rt, &probe, from);
}

pub(super) fn refusal<T>(result: Result<T, RuntimeError>) -> HostAttentionError {
    match result {
        Err(RuntimeError::HostAttention(error)) => error,
        Err(other) => panic!("expected a host attention refusal, got {other:?}"),
        Ok(_) => panic!("expected a host attention refusal"),
    }
}

pub(super) fn plain(f: &Fixture) -> Rt {
    runtime(&f.root, BIG, ReferenceFaultPlan::new()).0
}

#[test]
fn more_layers_than_the_plan_has_are_refused() {
    let f = two_layers();
    assert!(matches!(
        refusal(plain(&f).with_host_attention_layers(3)),
        HostAttentionError::TooManyLayers {
            requested: 3,
            available: 2
        }
    ));
}

#[test]
fn the_draft_head_and_rows_in_host_memory_refuse_each_other() {
    let f = draft_fixture(8);
    let load = || runtime(&f.root, BIG, ReferenceFaultPlan::new()).0;
    let mut rt = ok(load().with_host_attention_layers(1));
    assert!(matches!(
        refusal(rt.enable_qwen4_draft()),
        HostAttentionError::DraftHead { layers: 1 }
    ));
    assert!(!rt.qwen4_draft_enabled());
    let mut rt = load();
    ok(rt.enable_qwen4_draft());
    assert!(matches!(
        refusal(rt.with_host_attention_layers(1)),
        HostAttentionError::DraftHead { layers: 1 }
    ));
    let mut rt = load();
    ok(rt.enable_qwen4_draft());
    ok(rt.with_host_attention_layers(0));
}

#[test]
fn several_streams_and_rows_in_host_memory_refuse_each_other() {
    let f = two_layers();
    let mut rt = ok(plain(&f).with_host_attention_layers(1));
    assert!(matches!(
        refusal(rt.new_qwen4_streams(2, 8)),
        HostAttentionError::SeveralStreams {
            streams: 2,
            layers: 1
        }
    ));
    assert_eq!(rt.kv_cache_store().reserved_bytes(), 0);
    let one = ok(rt.new_qwen4_streams(1, 8));
    ok(rt.release_qwen4_streams(one));
    let mut rt = plain(&f);
    let streams = ok(rt.new_qwen4_streams(2, 8));
    assert!(matches!(
        refusal(rt.with_host_attention_layers(1)),
        HostAttentionError::StatesExist { layers: 1 }
    ));
    drop(streams);
}

#[test]
fn the_number_of_layers_does_not_change_under_a_retained_state() {
    let f = two_layers();
    let (mut rt, _) = serving(&f, 1, ReferenceFaultPlan::new());
    generate(&mut rt, &prompt(1, 9));
    let rt = ok(rt.with_host_attention_layers(1));
    assert!(matches!(
        refusal(rt.with_host_attention_layers(2)),
        HostAttentionError::StatesExist { layers: 2 }
    ));
}

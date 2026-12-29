//! Pinned rows reserved at the start: every state takes its own from them and
//! gives them back, on every way out, and nothing else is allocated in host
//! memory after. The digests with a reservation are in `qwen4_state_digests`.

use atlas_backend::{DeviceMemoryOperation, NumericalPrimitive};
use atlas_backend_cpu::{
    DeviceMemoryOutcome, ReferenceFaultPlan, ReferenceMemoryProbe, ReleaseKind,
};
use atlas_core::{LinearArithmetic, TokenId};
use atlas_runtime::{
    GenerationControl, GenerationError, GenerationObserver, GenerationOutcome, GenerationStep,
    GenerationStopReason, HostAttentionError, RuntimeError,
};
use atlas_testkit::ok;

use super::qwen4_host_rows::{
    generate, load_weights, plain, prompt, prompts, refusal, row_calls, rows_length, serving,
    two_layers,
};
use super::qwen4_parking_cases::{
    CAPACITY, FIRST_LENGTHS, assert_same, check_turns, request, standard_orders,
};
use super::qwen4_synthetic::{BIG, Fixture, Rt, runtime, unreleased_since};

/// A runtime that keeps nothing between generations, its weights loaded, with
/// `layers` layers in host memory.
fn lone(f: &Fixture, layers: u64, faults: ReferenceFaultPlan) -> (Rt, ReferenceMemoryProbe) {
    let (mut rt, probe) = runtime(&f.root, BIG, faults);
    load_weights(&mut rt);
    (ok(rt.with_host_attention_layers(layers)), probe)
}

fn events(probe: &ReferenceMemoryProbe) -> usize {
    ok(probe.events()).len()
}

/// The byte lengths allocated from journal entry `from` on.
fn allocated(probe: &ReferenceMemoryProbe, from: usize) -> Vec<u64> {
    ok(probe.events())[from..]
        .iter()
        .filter(|event| event.operation() == DeviceMemoryOperation::Allocate)
        .filter(|event| event.outcome() == DeviceMemoryOutcome::Completed)
        .map(|event| event.byte_len())
        .collect()
}

/// Whether every allocation of journal entries `from..to` has been released
/// explicitly.
fn released(probe: &ReferenceMemoryProbe, from: usize, to: usize) -> bool {
    let all = ok(probe.events());
    all[from..to]
        .iter()
        .filter(|event| event.operation() == DeviceMemoryOperation::Allocate)
        .all(|made| {
            all.iter().any(|event| {
                event.operation() == DeviceMemoryOperation::Release
                    && event.release_kind() == Some(ReleaseKind::Explicit)
                    && event.allocation() == made.allocation()
            })
        })
}

#[test]
fn without_layers_in_host_memory_a_reservation_does_nothing() {
    let f = two_layers();
    let journal = |reserve: bool| {
        let (mut rt, probe) = serving(&f, 0, ReferenceFaultPlan::new());
        if reserve {
            rt = ok(rt.reserve_host_rows(CAPACITY));
        }
        generate(&mut rt, &prompt(1, 33));
        ok(probe.timeline())
    };
    assert_eq!(journal(true), journal(false));
}

/// The allocations of a generation, of a second one and of a stream's.
fn allocations(rt: &mut Rt, probe: &ReferenceMemoryProbe) -> [Vec<u64>; 3] {
    let ids = prompt(1, 33);
    let mut measure = |run: &mut dyn FnMut(&mut Rt)| {
        let from = events(probe);
        run(rt);
        allocated(probe, from)
    };
    let first = measure(&mut |rt| {
        generate(rt, &ids);
    });
    let second = measure(&mut |rt| {
        generate(rt, &ids);
    });
    let stream = measure(&mut |rt| {
        let mut streams = ok(rt.new_qwen4_streams(1, CAPACITY));
        let tokens: Vec<TokenId> = ids.iter().map(|id| TokenId::new(*id)).collect();
        ok(rt.read_qwen4_stream_prompt(&mut streams, 0, &tokens));
        ok(rt.run_qwen4_streams_greedy(&mut streams, &[(0, tokens[0])]));
        ok(rt.release_qwen4_streams(streams));
    });
    [first, second, stream]
}

#[test]
fn every_pinned_allocation_is_made_by_the_reservation() {
    let f = two_layers();
    let (mut device, probe) = lone(&f, 0, ReferenceFaultPlan::new());
    let without = allocations(&mut device, &probe);
    for layers in [1, 2] {
        let pairs = 2 * layers as usize;
        let (rt, probe) = lone(&f, layers, ReferenceFaultPlan::new());
        let from = events(&probe);
        let mut rt = ok(rt.reserve_host_rows(CAPACITY));
        assert_eq!(allocated(&probe, from), vec![rows_length(&f); pairs]);
        let reserved = events(&probe);
        // No keys or values of those layers, in either memory, are allocated.
        let got = allocations(&mut rt, &probe);
        for (got, without) in got.iter().zip(&without) {
            assert_eq!(got.len() + pairs, without.len(), "{layers} layers");
        }
        assert!(!released(&probe, from, reserved));
        drop(rt);
        assert!(released(&probe, from, reserved), "{layers} layers");
    }
}

#[test]
fn a_failed_allocation_of_the_reservation_releases_the_earlier_ones() {
    let f = two_layers();
    for call in 1..=4 {
        let (rt, probe) = runtime(
            &f.root,
            BIG,
            ReferenceFaultPlan::new().fail_allocate_on_call(call),
        );
        let rt = ok(rt.with_host_attention_layers(2));
        assert_eq!(events(&probe), 0);
        match rt.reserve_host_rows(CAPACITY) {
            Err(RuntimeError::AttentionBackend { .. }) => {}
            Err(other) => panic!("call {call}: {other:?}"),
            Ok(_) => panic!("call {call}: reserved"),
        }
        assert_eq!(allocated(&probe, 0).len() as u64, call - 1);
        assert!(unreleased_since(&probe, 0).is_empty(), "call {call}");
    }
}

#[test]
fn a_failure_at_any_allocation_of_a_generation_gives_the_rows_back() {
    let f = two_layers();
    let ids = prompt(1, 33);
    let (mut clean, _) = lone(&f, 0, ReferenceFaultPlan::new());
    let want = generate(&mut clean, &ids);
    let (rt, probe) = lone(&f, 2, ReferenceFaultPlan::new());
    let mut rt = ok(rt.reserve_host_rows(CAPACITY));
    let first = allocated(&probe, 0).len() as u64 + 1;
    generate(&mut rt, &ids);
    let last = allocated(&probe, 0).len() as u64;
    assert!(last > first);
    for call in first..=last {
        let faults = ReferenceFaultPlan::new().fail_allocate_on_call(call);
        let (rt, probe) = lone(&f, 2, faults);
        let from = events(&probe);
        let mut rt = ok(rt.reserve_host_rows(CAPACITY));
        let reserved = events(&probe);
        assert!(rt.generate(request(&ids, 4)).is_err(), "call {call}");
        assert_eq!(rt.kv_cache_store().reserved_bytes(), 0);
        assert_same(&generate(&mut rt, &ids), &want);
        drop(rt);
        assert!(released(&probe, from, reserved), "call {call}");
    }
}

#[test]
fn rows_that_are_not_cleared_change_nothing() {
    let f = two_layers();
    let turns = [prompt(1, 33), prompt(2, 9), prompt(1, 33)];
    for arithmetic in [LinearArithmetic::Precise, LinearArithmetic::Fast] {
        let (clean, _) = lone(&f, 0, ReferenceFaultPlan::new());
        let mut clean = clean.with_linear_arithmetic(arithmetic);
        for layers in [1, 2] {
            let (rt, probe) = lone(&f, layers, ReferenceFaultPlan::new());
            let rt = rt.with_linear_arithmetic(arithmetic);
            let mut rt = ok(rt.reserve_host_rows(CAPACITY));
            for ids in &turns {
                let from = events(&probe);
                ok(rt.poison_reserved_rows());
                let filled = ok(probe.events())[from..]
                    .iter()
                    .filter(|event| event.byte_len() == rows_length(&f))
                    .count();
                assert_eq!(filled as u64, 2 * layers);
                assert_same(&generate(&mut rt, ids), &generate(&mut clean, ids));
            }
        }
    }
}

#[test]
fn a_state_takes_the_rows_it_needs_and_no_second_one_has_them() {
    let f = two_layers();
    let (rt, _) = lone(&f, 2, ReferenceFaultPlan::new());
    let mut rt = ok(rt.reserve_host_rows(16));
    let smaller = ok(rt.new_qwen4_state(8));
    assert!(matches!(
        refusal(rt.new_qwen4_state(8)),
        HostAttentionError::RowsInUse
    ));
    ok(rt.release_qwen4_state(smaller));
    assert!(matches!(
        refusal(rt.new_qwen4_state(17)),
        HostAttentionError::RowsTooSmall {
            rows: 17,
            reserved: 16
        }
    ));
    assert!(matches!(
        refusal(rt.new_qwen4_streams(1, 17)),
        HostAttentionError::RowsTooSmall { .. }
    ));
    assert_eq!(rt.kv_cache_store().reserved_bytes(), 0);
    match rt.generate(request(&prompt(1, 20), 4)) {
        Err(RuntimeError::Generation(error)) => match *error {
            GenerationError::StateCreation { primary, .. } => assert!(matches!(
                *primary,
                RuntimeError::HostAttention(HostAttentionError::RowsTooSmall { .. })
            )),
            other => panic!("unexpected generation error {other:?}"),
        },
        other => panic!("expected the refusal, got {other:?}"),
    }
    generate(&mut rt, &prompt(1, 9));
    let whole = ok(rt.new_qwen4_state(16));
    ok(rt.release_qwen4_state(whole));
}

#[test]
fn a_reservation_fixes_the_number_of_layers() {
    let f = two_layers();
    let (rt, _) = lone(&f, 1, ReferenceFaultPlan::new());
    let rt = ok(rt.reserve_host_rows(CAPACITY));
    let rt = ok(rt.with_host_attention_layers(1));
    assert!(matches!(
        refusal(rt.with_host_attention_layers(2)),
        HostAttentionError::RowsReserved { layers: 2 }
    ));
    let (rt, _) = lone(&f, 1, ReferenceFaultPlan::new());
    let rt = ok(rt.reserve_host_rows(CAPACITY));
    assert!(matches!(
        refusal(rt.reserve_host_rows(CAPACITY)),
        HostAttentionError::RowsReserved { layers: 1 }
    ));
    let (mut rt, _) = serving(&f, 1, ReferenceFaultPlan::new());
    generate(&mut rt, &prompt(1, 9));
    assert!(matches!(
        refusal(rt.reserve_host_rows(CAPACITY)),
        HostAttentionError::StatesExist { layers: 1 }
    ));
    ok(ok(plain(&f).reserve_host_rows(CAPACITY)).reserve_host_rows(CAPACITY));
}

#[test]
fn a_state_made_before_the_reservation_keeps_its_own_rows() {
    let f = two_layers();
    let (mut rt, probe) = lone(&f, 2, ReferenceFaultPlan::new());
    let from = events(&probe);
    let early = ok(rt.new_qwen4_state(8));
    let made = events(&probe);
    let mut rt = ok(rt.reserve_host_rows(CAPACITY));
    ok(rt.release_qwen4_state(early));
    assert!(released(&probe, from, made));
    let next = ok(rt.new_qwen4_state(CAPACITY));
    ok(rt.release_qwen4_state(next));
}

#[test]
fn a_retained_state_that_holds_the_rows_releases_them_with_the_runtime() {
    let f = two_layers();
    let (rt, probe) = serving(&f, 2, ReferenceFaultPlan::new());
    let from = events(&probe);
    let mut rt = ok(rt.reserve_host_rows(CAPACITY));
    let reserved = events(&probe);
    generate(&mut rt, &prompt(1, 33));
    drop(rt);
    assert!(released(&probe, from, reserved));
}

#[test]
fn conversations_taking_turns_with_a_reservation_equal_each_one_alone() {
    let f = two_layers();
    for layers in [1, 2] {
        let make = || {
            let rt = ok(plain(&f).with_host_attention_layers(layers));
            ok(rt.reserve_host_rows(CAPACITY))
        };
        for order in &standard_orders() {
            for first in FIRST_LENGTHS {
                check_turns(&make, &first, order, 15);
            }
        }
    }
}

#[test]
fn after_a_failed_wait_of_a_release_the_next_state_waits_before_it_takes_the_rows() {
    let f = two_layers();
    let ids = prompt(1, 33);
    let (mut fresh, _) = lone(&f, 0, ReferenceFaultPlan::new());
    let want = generate(&mut fresh, &ids);
    let waits = |probe: &ReferenceMemoryProbe, from: usize| {
        ok(probe.operations())[from..]
            .iter()
            .filter(|operation| **operation == DeviceMemoryOperation::Synchronize)
            .count()
    };
    let (rt, probe) = lone(&f, 2, ReferenceFaultPlan::new());
    let mut rt = ok(rt.reserve_host_rows(CAPACITY));
    generate(&mut rt, &ids);
    // The last wait of a generation without reuse is its release's.
    let release = waits(&probe, 0) as u64;
    let from = events(&probe);
    generate(&mut rt, &ids);
    let settled = waits(&probe, from);
    // Settled rows are lent without a wait.
    assert_ne!(
        ok(probe.operations())[from],
        DeviceMemoryOperation::Synchronize
    );

    let faults = ReferenceFaultPlan::new().fail_wait_on_call(release);
    let (rt, probe) = lone(&f, 2, faults);
    let mut rt = ok(rt.reserve_host_rows(CAPACITY));
    assert!(rt.generate(request(&ids, 4)).is_err());
    let from = events(&probe);
    assert_same(&generate(&mut rt, &ids), &want);
    assert_eq!(
        ok(probe.operations())[from],
        DeviceMemoryOperation::Synchronize
    );
    assert_eq!(waits(&probe, from), settled + 1);
    let from = events(&probe);
    assert_same(&generate(&mut rt, &ids), &want);
    assert_eq!(waits(&probe, from), settled);
}

/// Stops at one prompt position, or after so many generated tokens.
struct Stops {
    prompt: Option<u64>,
    generated: usize,
}

impl GenerationObserver for Stops {
    fn generated(&mut self, _step: &GenerationStep) -> GenerationControl {
        self.generated = self.generated.saturating_sub(1);
        match self.generated {
            0 => GenerationControl::Stop,
            _ => GenerationControl::Continue,
        }
    }

    fn prompt_token(&mut self, position: u64) -> GenerationControl {
        match self.prompt == Some(position) {
            true => GenerationControl::Stop,
            false => GenerationControl::Continue,
        }
    }
}

/// A server's runtime: reuse, parking, the rows reserved, prompts in chunks.
fn reserved_server(f: &Fixture, faults: ReferenceFaultPlan) -> (Rt, ReferenceMemoryProbe) {
    let (mut rt, probe) = serving(f, 2, faults);
    load_weights(&mut rt);
    let rt = rt.with_prompt_chunk(8);
    (ok(rt.reserve_host_rows(CAPACITY)), probe)
}

/// What a runtime of its own, with every row on the device, gives for `ids`.
fn fresh(f: &Fixture, ids: &[u64]) -> GenerationOutcome {
    generate(&mut plain(f), ids)
}

/// The failed request again, another conversation and the first one gone on
/// with, each as a fresh runtime gives it.
fn serves_on(f: &Fixture, rt: &mut Rt) {
    let [first, other, longer, _] = prompts();
    for ids in [other, first, longer] {
        assert_same(&generate(rt, &ids), &fresh(f, &ids));
    }
}

#[test]
fn a_request_that_fails_in_a_prompt_chunk_or_a_decode_step_leaves_the_rows_usable() {
    let f = two_layers();
    let [first, other, ..] = prompts();
    let (mut in_prompt, mut in_decode) = (0, 0);
    for call in 1..600 {
        let faults = ReferenceFaultPlan::new()
            .fail_numerical_on_call(NumericalPrimitive::GroupedAttention, call);
        let (mut rt, _) = reserved_server(&f, faults);
        // Calls that fall into the first request are of no use here.
        if rt.generate(request(&first, 4)).is_err() {
            continue;
        }
        let Err(error) = rt.generate(request(&other, 4)) else {
            break;
        };
        match error {
            RuntimeError::Generation(error) => match *error {
                GenerationError::StepFailed {
                    completed_steps: 0,
                    position,
                    ..
                } if position + 1 < other.len() as u64 => in_prompt += 1,
                GenerationError::StepFailed { .. } => in_decode += 1,
                other => panic!("call {call}: {other:?}"),
            },
            other => panic!("call {call}: {other:?}"),
        }
        serves_on(&f, &mut rt);
    }
    assert!(in_prompt > 0 && in_decode > 0, "{in_prompt}, {in_decode}");
}

/// Parks the first conversation for the second and goes on with it, with
/// `operation` of the turn `turn` on keys or values failing once.
fn a_server_survives_a_fault_at_a_switch(operation: DeviceMemoryOperation, turn: usize) {
    let f = two_layers();
    let turns = prompts();
    let (mut clean, probe) = reserved_server(&f, ReferenceFaultPlan::new());
    let mut mark = 0;
    for (at, ids) in turns.iter().enumerate().take(turn + 1) {
        if at == turn {
            mark = events(&probe);
        }
        generate(&mut clean, ids);
    }
    let calls = row_calls(&probe, operation, mark, rows_length(&f));
    assert!(!calls.is_empty());
    for call in [calls[0], calls[calls.len() - 1]] {
        let faults = match operation {
            DeviceMemoryOperation::CopyToHost => {
                ReferenceFaultPlan::new().fail_copy_to_host_on_call(call)
            }
            _ => ReferenceFaultPlan::new().fail_populate_on_call(call),
        };
        let (mut rt, _) = reserved_server(&f, faults);
        for (at, ids) in turns.iter().enumerate().take(3) {
            let got = generate(&mut rt, ids);
            assert_same(&got, &fresh(&f, ids));
            if at == 2 {
                assert_eq!(got.reused_prompt_tokens(), 0, "call {call}: no fault");
            }
        }
        serves_on(&f, &mut rt);
    }
}

#[test]
fn a_failed_copy_out_while_parking_leaves_the_rows_usable() {
    a_server_survives_a_fault_at_a_switch(DeviceMemoryOperation::CopyToHost, 1);
}

#[test]
fn a_failed_copy_in_while_returning_leaves_the_rows_usable() {
    a_server_survives_a_fault_at_a_switch(DeviceMemoryOperation::PopulateFromHost, 2);
}

#[test]
fn a_client_that_leaves_leaves_the_rows_usable() {
    let f = two_layers();
    let [first, ..] = prompts();
    for (prompt_at, tokens) in [(Some(10), 0), (None, 2)] {
        let (mut rt, _) = reserved_server(&f, ReferenceFaultPlan::new());
        let mut stops = Stops {
            prompt: prompt_at,
            generated: tokens,
        };
        let got = ok(rt.generate_observed(request(&first, 4), &mut stops));
        assert_eq!(got.stop_reason(), GenerationStopReason::Observer);
        assert_eq!(got.tokens().len(), tokens);
        serves_on(&f, &mut rt);
    }
}

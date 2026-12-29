//! Parked Qwen4 conversations on the CPU backend: they come back unchanged, the
//! limit holds, and a failed copy costs a reading, never a wrong reply.

use atlas_backend::DeviceMemoryOperation;
use atlas_backend_cpu::{ReferenceDeviceMemory, ReferenceFaultPlan, ReferenceMemoryProbe};
use atlas_core::LinearArithmetic;
use atlas_runtime::{GenerationControl, GenerationObserver, GenerationStep, GenerationStopReason};
use atlas_testkit::ok;
use atlas_testkit::qwen4_fixture::tiny_config_json;

use super::qwen4_parking_cases::{
    CAPACITY, Conversation, FIRST_LENGTHS, Turn, assert_same, check_turns, request, standard_orders,
};
use super::qwen4_synthetic::{BIG, Fixture, Rt, fixture, packed_fixture, runtime};

const VOCABULARY: u64 = 15;

fn plain(f: &Fixture) -> Rt {
    runtime(&f.root, BIG, ReferenceFaultPlan::new()).0
}

fn reusing(f: &Fixture) -> Rt {
    plain(f).with_sequence_reuse(CAPACITY)
}

fn talk(f: &Fixture, seed: u64, first: usize) -> Conversation<ReferenceDeviceMemory> {
    Conversation::new(reusing(f), seed, first, VOCABULARY, 4)
}

#[test]
fn conversations_taking_turns_equal_each_one_alone() {
    for f in [fixture(&tiny_config_json()), packed_fixture()] {
        for arithmetic in [LinearArithmetic::Precise, LinearArithmetic::Fast] {
            let make = || plain(&f).with_linear_arithmetic(arithmetic);
            for order in &standard_orders() {
                for first in FIRST_LENGTHS {
                    check_turns(&make, &first, order, VOCABULARY);
                }
            }
        }
    }
}

#[test]
fn a_long_conversation_survives_a_short_request_in_between() {
    let f = fixture(&tiny_config_json());
    let mut shared = reusing(&f).with_conversation_parking(Some(1 << 30));
    let mut long = talk(&f, 1, 40);
    assert_eq!(long.check(&mut shared), (0, 0));
    assert_eq!(talk(&f, 2, 3).check(&mut shared).0, 0);
    assert_eq!(shared.parked_conversation_tokens(), [43]);
    long.follow(Turn::Extend(2));
    assert_eq!(long.check(&mut shared), (43, 43));
    assert_eq!(shared.parked_conversation_tokens(), [6]);
}

#[test]
fn a_side_request_at_the_full_limit_costs_a_long_conversation_nothing() {
    let f = fixture(&tiny_config_json());
    // Room for the long one and at most 20 tokens more.
    let row = (parked_size(&f, 36) - parked_size(&f, 20)) / 16;
    let limit = parked_size(&f, 36) + 4084 * row;
    let mut shared = plain(&f)
        .with_prompt_chunk(512)
        .with_sequence_reuse(4200)
        .with_conversation_parking(Some(limit));
    let long: Vec<u64> = (0..4100).map(|at| (at * 5 + 3) % VOCABULARY).collect();
    ok(shared.generate(request(&long, 4)));
    for seed in 1..4 {
        talk(&f, seed, 3).check(&mut shared);
        assert_eq!(shared.parked_conversation_tokens(), [4103]);
    }
    let again = [&long[..], &[9]].concat();
    let again = ok(shared.generate(request(&again, 1)));
    assert_eq!(again.reused_prompt_tokens(), 4100);
}

#[test]
#[ignore = "two conversations of 4,100 tokens against twins; about 100 s unoptimised"]
fn a_side_request_at_the_full_limit_costs_the_long_conversations_nothing() {
    const ROWS: u64 = 4200;
    let f = fixture(&tiny_config_json());
    let make = || plain(&f).with_prompt_chunk(512).with_sequence_reuse(ROWS);
    let long = |seed| Conversation::new(make(), seed, 4100, VOCABULARY, 4);
    let mut unlimited = make().with_conversation_parking(Some(1 << 40));
    long(1).check(&mut unlimited);
    talk(&f, 2, 3).check(&mut unlimited);
    let limit = 2 * unlimited.parked_conversation_bytes();
    let mut shared = make().with_conversation_parking(Some(limit));
    let mut all = [long(1), long(2)];
    for one in &mut all {
        one.check(&mut shared);
    }
    for seed in 3..6 {
        talk(&f, seed, 3).check(&mut shared);
        assert_eq!(shared.parked_conversation_tokens(), [4103, 4103]);
    }
    for one in &mut all {
        one.follow(Turn::Extend(1));
        assert_eq!(one.check(&mut shared), (4103, 4103));
    }
}

#[test]
fn of_several_conversations_the_one_that_reaches_furthest_goes_on() {
    let f = fixture(&tiny_config_json());
    let long = talk(&f, 1, 20).prompt;
    let short = &long[..10];
    let next = [&long[..], &[9, 4]].concat();
    // The shorter one is parked too, or still live.
    for side_request in [true, false] {
        let mut shared = reusing(&f).with_conversation_parking(Some(1 << 30));
        ok(shared.generate(request(&long, 4)));
        talk(&f, 2, 3).check(&mut shared);
        assert_eq!(
            ok(shared.generate(request(short, 4))).reused_prompt_tokens(),
            0
        );
        if side_request {
            talk(&f, 3, 3).check(&mut shared);
        }
        let got = ok(shared.generate(request(&next, 4)));
        assert_same(&got, &ok(plain(&f).generate(request(&next, 4))));
        assert_eq!(got.reused_prompt_tokens(), 20);
    }
}

/// Host bytes a parked conversation of `first` prompt tokens takes.
fn parked_size(f: &Fixture, first: usize) -> u64 {
    let mut shared = reusing(f).with_conversation_parking(Some(1 << 30));
    talk(f, 1, first).check(&mut shared);
    talk(f, 2, 3).check(&mut shared);
    shared.parked_conversation_bytes()
}

#[test]
fn the_least_recently_used_conversation_is_dropped_and_read_again() {
    let f = fixture(&tiny_config_json());
    // Two of up to 31 tokens, not three of 23.
    let limit = 2 * parked_size(&f, 28);
    assert!(3 * parked_size(&f, 20) > limit);
    let mut shared = reusing(&f).with_conversation_parking(Some(limit));
    let mut all: Vec<_> = (1..=4).map(|seed| talk(&f, seed, 20)).collect();
    let mut parked = Vec::new();
    for one in &mut all {
        one.check(&mut shared);
        parked.push(shared.parked_conversation_tokens());
        assert!(shared.parked_conversation_bytes() <= limit);
    }
    assert_eq!(parked, [vec![], vec![23], vec![23, 23], vec![23, 23]]);
    // The first is gone, the second and third are parked, the fourth is live. While
    // the second comes back it still counts, so parking the fourth drops the third.
    all[1].follow(Turn::Extend(1));
    assert_eq!(all[1].check(&mut shared), (23, 23));
    assert_eq!(shared.parked_conversation_tokens(), [23]);
    all[0].follow(Turn::Extend(1));
    assert_eq!(all[0].check(&mut shared).0, 0);
    assert_eq!(shared.parked_conversation_tokens(), [23, 28]);
    all[3].follow(Turn::Extend(1));
    assert_eq!(all[3].check(&mut shared), (23, 23));
    all[2].follow(Turn::Extend(1));
    assert_eq!(all[2].check(&mut shared).0, 0);
    assert!(shared.parked_conversation_bytes() <= limit);
}

#[test]
fn at_the_limit_the_returning_conversation_wins_over_the_live_one() {
    let f = fixture(&tiny_config_json());
    let limit = parked_size(&f, 20);
    let mut shared = reusing(&f).with_conversation_parking(Some(limit));
    let (mut a, mut b) = (talk(&f, 1, 20), talk(&f, 2, 20));
    a.check(&mut shared);
    b.check(&mut shared);
    assert_eq!(shared.parked_conversation_tokens(), [23]);
    // Both do not fit in host memory at once: `b` is given up, `a` comes back.
    a.follow(Turn::Extend(1));
    assert_eq!(a.check(&mut shared), (23, 23));
    assert_eq!(shared.parked_conversation_tokens(), [0_u64; 0]);
    b.follow(Turn::Extend(1));
    assert_eq!(b.check(&mut shared).0, 0);
    // With one byte less nothing is ever parked.
    let mut shared = reusing(&f).with_conversation_parking(Some(limit - 1));
    talk(&f, 1, 20).check(&mut shared);
    talk(&f, 2, 20).check(&mut shared);
    assert_eq!(shared.parked_conversation_tokens(), [0_u64; 0]);
}

#[test]
fn a_conversation_over_the_limit_pushes_nothing_out() {
    let f = fixture(&tiny_config_json());
    let mut shared = reusing(&f).with_conversation_parking(Some(parked_size(&f, 20)));
    let mut small = talk(&f, 1, 20);
    small.check(&mut shared);
    talk(&f, 2, 40).check(&mut shared);
    talk(&f, 3, 45).check(&mut shared);
    assert_eq!(shared.parked_conversation_tokens(), [23]);
    small.follow(Turn::Extend(1));
    assert_eq!(small.check(&mut shared), (23, 23));
}

#[test]
fn a_returned_conversation_fits_a_state_of_another_capacity() {
    let f = fixture(&tiny_config_json());
    let mut shared = plain(&f)
        .with_sequence_reuse(30)
        .with_conversation_parking(Some(1 << 30));
    let mut a = talk(&f, 1, 20);
    a.check(&mut shared);
    talk(&f, 2, 5).check(&mut shared);
    a.follow(Turn::Extend(25));
    assert_eq!(a.check(&mut shared), (23, 23));
}

/// Runs A, B, then A again under `faults`; the operations of the last turn.
fn interrupted(f: &Fixture, faults: ReferenceFaultPlan) -> (u64, Vec<DeviceMemoryOperation>) {
    let (made, probe): (Rt, ReferenceMemoryProbe) = runtime(&f.root, BIG, faults);
    let mut shared = made
        .with_sequence_reuse(CAPACITY)
        .with_conversation_parking(Some(1 << 30));
    let (mut a, mut b) = (talk(f, 1, 33), talk(f, 2, 18));
    a.check(&mut shared);
    b.check(&mut shared);
    a.follow(Turn::Extend(2));
    let before = ok(probe.operations()).len();
    let (reused, _) = a.check(&mut shared);
    let operations = ok(probe.operations()).split_off(before);
    // Whatever failed, the server goes on, and later turns are right too.
    b.follow(Turn::Reword(2));
    b.check(&mut shared);
    a.follow(Turn::Reword(2));
    let (later, alone) = a.check(&mut shared);
    assert_eq!(later, alone);
    (reused, operations)
}

fn count(operations: &[DeviceMemoryOperation], wanted: DeviceMemoryOperation) -> u64 {
    operations.iter().filter(|one| **one == wanted).count() as u64
}

#[test]
fn a_failed_copy_at_any_piece_costs_a_reading_and_no_wrong_token() {
    let f = fixture(&tiny_config_json());
    let (reused, last_turn) = interrupted(&f, ReferenceFaultPlan::new());
    assert_eq!(reused, 36);
    let pieces = count(&last_turn, DeviceMemoryOperation::CopyToHost);
    assert!(pieces > 4, "{pieces} pieces");
    // A's first parking fails at each of its pieces: A is read again.
    for call in 1..=pieces {
        let faults = ReferenceFaultPlan::new().fail_copy_to_host_on_call(call);
        assert_eq!(interrupted(&f, faults).0, 0, "copy {call} to the host");
    }
    // B's parking fails at each piece: A still comes back.
    for call in pieces + 1..=2 * pieces {
        let faults = ReferenceFaultPlan::new().fail_copy_to_host_on_call(call);
        assert_eq!(interrupted(&f, faults).0, 36, "copy {call} to the host");
    }
}

/// Populate calls before the last turn of `interrupted`, and those that bring A back.
fn returning_calls(f: &Fixture) -> (u64, u64) {
    let (made, probe) = runtime(&f.root, BIG, ReferenceFaultPlan::new());
    let mut shared = made
        .with_sequence_reuse(CAPACITY)
        .with_conversation_parking(Some(1 << 30));
    let (mut a, mut b) = (talk(f, 1, 33), talk(f, 2, 18));
    a.check(&mut shared);
    b.check(&mut shared);
    a.follow(Turn::Extend(2));
    let populate = DeviceMemoryOperation::PopulateFromHost;
    let all = ok(probe.operations());
    let (before, calls) = (count(&all, populate), all.len());
    a.check(&mut shared);
    let turn = ok(probe.operations()).split_off(calls);
    let copied = turn
        .iter()
        .rposition(|one| *one == DeviceMemoryOperation::CopyToHost);
    let back = turn[copied.map_or(0, |at| at + 1)..]
        .iter()
        .take_while(|one| **one == populate);
    (before, back.count() as u64)
}

#[test]
fn a_failed_return_at_any_piece_costs_a_reading_and_no_wrong_token() {
    let f = fixture(&tiny_config_json());
    let (before, pieces) = returning_calls(&f);
    assert!(pieces > 4, "{pieces} pieces");
    for call in before + 1..=before + pieces {
        let faults = ReferenceFaultPlan::new().fail_populate_on_call(call);
        assert_eq!(interrupted(&f, faults).0, 0, "copy {call} to the device");
    }
}

#[test]
fn a_parked_conversation_outlives_a_request_that_failed_on_the_device() {
    let f = fixture(&tiny_config_json());
    let run = |faults| {
        let (made, probe) = runtime(&f.root, BIG, faults);
        let mut shared = made
            .with_sequence_reuse(CAPACITY)
            .with_conversation_parking(Some(1 << 30));
        let mut a = talk(&f, 1, 20);
        a.check(&mut shared);
        let second = shared.generate(request(&talk(&f, 2, 18).prompt, 4));
        let uploads = count(
            &ok(probe.operations()),
            DeviceMemoryOperation::PopulateFromHost,
        );
        assert_eq!(shared.parked_conversation_tokens(), [23]);
        a.follow(Turn::Extend(1));
        (second.is_ok(), a.check(&mut shared).0, uploads)
    };
    let (answered, reused, uploads) = run(ReferenceFaultPlan::new());
    assert_eq!((answered, reused), (true, 23));
    let (answered, reused, _) = run(ReferenceFaultPlan::new().fail_populate_on_call(uploads));
    assert_eq!((answered, reused), (false, 23));
}

/// Stops the run before the prompt token at `prompt`, or after `generated` tokens.
struct Leaves {
    prompt: Option<u64>,
    generated: usize,
}

impl GenerationObserver for Leaves {
    fn generated(&mut self, _step: &GenerationStep) -> GenerationControl {
        self.generated -= 1;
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

#[test]
fn a_conversation_whose_client_left_is_parked_as_far_as_it_was_read() {
    let f = fixture(&tiny_config_json());
    let cases = [
        (Some(0), 9, 0),
        (Some(21), 9, 21),
        (Some(29), 9, 29),
        (None, 1, 30),
        (None, 2, 31),
    ];
    for (prompt, generated, held) in cases {
        let mut shared = plain(&f)
            .with_prompt_chunk(8)
            .with_sequence_reuse(CAPACITY)
            .with_conversation_parking(Some(1 << 30));
        let a = talk(&f, 1, 30);
        let mut leaves = Leaves { prompt, generated };
        let stopped = ok(shared.generate_observed(request(&a.prompt, 4), &mut leaves));
        assert_eq!(stopped.stop_reason(), GenerationStopReason::Observer);
        talk(&f, 2, 20).check(&mut shared);
        let parked = match held {
            0 => vec![],
            tokens => vec![tokens],
        };
        assert_eq!(shared.parked_conversation_tokens(), parked);
        // The client comes back with the prompt and what it saw of the reply.
        let seen = stopped.tokens().iter().map(|token| token.value());
        let again: Vec<u64> = a.prompt.iter().copied().chain(seen).collect();
        let got = ok(shared.generate(request(&again, 4)));
        assert_same(&got, &ok(plain(&f).generate(request(&again, 4))));
        assert_eq!(got.reused_prompt_tokens(), held);
    }
}

#[test]
fn without_parking_nothing_is_copied_to_the_host_and_every_switch_reads_again() {
    let f = fixture(&tiny_config_json());
    let (made, probe) = runtime(&f.root, BIG, ReferenceFaultPlan::new());
    let mut shared = made.with_sequence_reuse(CAPACITY);
    let (mut a, mut b) = (talk(&f, 1, 20), talk(&f, 2, 20));
    a.check(&mut shared);
    b.check(&mut shared);
    a.follow(Turn::Extend(1));
    assert_eq!(a.check(&mut shared).0, 0);
    assert_eq!(shared.parked_conversation_bytes(), 0);
    let copies = count(&ok(probe.operations()), DeviceMemoryOperation::CopyToHost);
    assert_eq!(copies, 0);
}

#[test]
fn dropping_the_retained_sequence_drops_the_parked_ones() {
    let f = fixture(&tiny_config_json());
    let mut shared = reusing(&f).with_conversation_parking(Some(1 << 30));
    let mut a = talk(&f, 1, 20);
    a.check(&mut shared);
    talk(&f, 2, 20).check(&mut shared);
    assert_eq!(shared.parked_conversation_tokens(), [23]);
    ok(shared.drop_retained_sequence());
    assert_eq!(shared.parked_conversation_bytes(), 0);
    a.follow(Turn::Extend(1));
    assert_eq!(a.check(&mut shared).0, 0);
}

#[test]
fn a_parked_row_holds_its_keys_and_values_in_two_bytes_an_element() {
    let f = fixture(&tiny_config_json());
    // Sixteen rows more: keys and values of 2 kv heads of 8, the token id and
    // its copy in the n-gram layer; four groups more of pooled keys 8 wide.
    let rows = 16 * (2 * (2 * 8 * 2) + 8 + 4);
    let groups = 4 * (8 * 2);
    assert_eq!(parked_size(&f, 36) - parked_size(&f, 20), rows + groups);
}

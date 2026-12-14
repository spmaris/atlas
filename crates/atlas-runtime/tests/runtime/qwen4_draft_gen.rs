//! Drafting generation on the CPU backend equals plain greedy generation.

use atlas_backend_cpu::ReferenceFaultPlan;
use atlas_runtime::DraftStats;

use super::qwen4_draft_cases::{PROMPT, draft_fixture};
use super::qwen4_draft_gen_cases::{
    Turn, check, check_split_undo, conversation, filler, mixed, plain_picks, right, wrong,
};
use super::qwen4_synthetic::{BIG, Rt, runtime};

fn make(root: &std::path::Path, chunk: u64) -> impl Fn() -> Rt + '_ {
    move || {
        runtime(root, BIG, ReferenceFaultPlan::new())
            .0
            .with_prompt_chunk(chunk)
    }
}

fn total(stats: &[DraftStats]) -> DraftStats {
    stats
        .iter()
        .fold(DraftStats::default(), |sum, s| DraftStats {
            drafted: sum.drafted + s.drafted,
            accepted: sum.accepted + s.accepted,
            rollbacks: sum.rollbacks + s.rollbacks,
            trunk_walks: sum.trunk_walks + s.trunk_walks,
            head_calls: sum.head_calls + s.head_calls,
            head_nanoseconds: sum.head_nanoseconds + s.head_nanoseconds,
        })
}

#[test]
fn drafting_with_the_head_equals_plain_generation_at_every_tau() {
    let f = draft_fixture(8);
    let long = filler(4, 13);
    let turns = [Turn::new(&PROMPT, 9), Turn::new(&long, 12)];
    for chunk in [1, 4] {
        for tau in [0.0, 0.3, 2.0] {
            let stats = total(&check(&make(&f.root, chunk), &turns, false, tau, None));
            if tau > 1.0 {
                assert_eq!(stats.drafted, 0);
            }
        }
    }
}

#[test]
fn accepted_drafts_emit_two_steps_per_walk() {
    let f = draft_fixture(8);
    let turns = [Turn::new(&PROMPT, 9)];
    let stats = total(&check(&make(&f.root, 2), &turns, false, 0.0, Some(right)));
    assert_eq!((stats.drafted, stats.accepted, stats.rollbacks), (4, 4, 0));
    assert_eq!(stats.trunk_walks, 5);
}

#[test]
fn rejected_drafts_undo_the_second_row_at_every_slot() {
    let f = draft_fixture(8);
    let long = filler(5, 11);
    let turns = [Turn::new(&PROMPT, 14), Turn::new(&long, 13)];
    let stats = total(&check(&make(&f.root, 3), &turns, false, 0.0, Some(wrong)));
    assert_eq!((stats.accepted, stats.rollbacks), (0, stats.drafted));
    assert_eq!(stats.drafted, 13 + 12);
    let stats = total(&check(&make(&f.root, 3), &turns, false, 0.0, Some(mixed)));
    assert!(stats.accepted > 0 && stats.rollbacks > 0);
}

#[test]
fn held_state_after_drafting_serves_every_reuse_turn() {
    let f = draft_fixture(8);
    for hook in [right, wrong, mixed] {
        let stats = total(&conversation(&make(&f.root, 4), hook, (None, None)));
        assert!(stats.drafted > 0);
    }
}

#[test]
fn a_stop_on_the_first_row_of_a_drafted_walk_undoes_the_second() {
    // Reuse marks the first step, which walks alone: drafted walks start at the second.
    let f = draft_fixture(8);
    let first = filler(1, 9);
    let picks = plain_picks(&mut make(&f.root, 4)(), &first, 7);
    let stop = (1..picks.len())
        .step_by(2)
        .find(|&index| !picks[..index].contains(&picks[index]))
        .map(|index| picks[index]);
    let stop = stop.unwrap_or_else(|| panic!("no fresh stop token in {picks:?}"));
    let stats = conversation(&make(&f.root, 4), right, (Some(stop), None));
    assert_eq!(stats[0].rollbacks, 1);
    let stats = conversation(&make(&f.root, 4), right, (None, Some(2)));
    assert_eq!(stats[0].rollbacks, 1);
    let stats = conversation(&make(&f.root, 4), right, (None, Some(3)));
    assert_eq!(stats[0].rollbacks, 0);
}

#[test]
fn split_walks_undo_to_any_kept_row() {
    let f = draft_fixture(8);
    for rows in [2, 4] {
        check_split_undo(&make(&f.root, 1), rows);
    }
}

//! Drafting generation on the CPU backend equals plain greedy generation.

use atlas_backend_cpu::ReferenceFaultPlan;
use atlas_runtime::DraftStats;

use super::qwen4_draft_cases::{PROMPT, draft_fixture};
use super::qwen4_draft_gen_cases::{
    Turn, check, check_adaptive, check_at, check_limited, check_split_undo, conversation, deep,
    filler, mixed, plain_picks, right, wrong,
};
use super::qwen4_synthetic::{BIG, Rt, runtime};

pub(super) fn make(root: &std::path::Path, chunk: u64) -> impl Fn() -> Rt + '_ {
    move || {
        runtime(root, BIG, ReferenceFaultPlan::new())
            .0
            .with_prompt_chunk(chunk)
    }
}

pub(super) fn total(stats: &[DraftStats]) -> DraftStats {
    stats.iter().fold(DraftStats::default(), |mut sum, s| {
        sum.add(s);
        sum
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
    for rows in [2, 3, 4] {
        check_split_undo(&make(&f.root, 1), rows);
    }
}

#[test]
fn adaptive_drafting_equals_plain_generation_and_repeats_alike() {
    let f = draft_fixture(8);
    let long = filler(4, 13);
    let turns = [Turn::new(&PROMPT, 9), Turn::new(&long, 12)];
    for depth in 1..=3 {
        let adaptive = total(&check_adaptive(&make(&f.root, 3), &turns, depth, None));
        let fixed = total(&check_at(
            &make(&f.root, 3),
            &turns,
            false,
            deep(depth),
            None,
        ));
        assert!(adaptive.trunk_walks > 0 && fixed.drafted > 0);
        assert!(
            adaptive.drafted < fixed.drafted,
            "the head's low confidence must withhold drafts the fixed policy makes"
        );
        assert_ne!(adaptive.walks_by_drafts, fixed.walks_by_drafts);
        let stats = total(&check_adaptive(
            &make(&f.root, 3),
            &turns,
            depth,
            Some(mixed),
        ));
        assert!(stats.drafted > 0 && stats.accepted > 0 && stats.rollbacks > 0);
    }
}

#[test]
fn drafting_with_a_limited_head_equals_plain_generation() {
    let f = draft_fixture(8);
    let long = filler(4, 13);
    let turns = [Turn::new(&PROMPT, 9), Turn::new(&long, 12)];
    for subset in [vec![6], vec![14, 2, 9], (0..16).collect::<Vec<u64>>()] {
        for depth in 1..=3 {
            let stats = total(&check_limited(
                &make(&f.root, 3),
                &turns,
                &subset,
                deep(depth),
            ));
            assert!(stats.drafted > 0);
        }
    }
}

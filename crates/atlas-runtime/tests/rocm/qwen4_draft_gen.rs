//! Drafting generation on ROCm equals plain greedy generation, step for step
//! and across reuse turns (ignored: needs ROCm).

use atlas_core::Summation;

use super::qwen4_draft::cases::{PROMPT, draft_fixture};
use super::qwen4_reuse::runtime;
#[path = "../runtime/qwen4_draft_gen_cases.rs"]
mod gen_cases;
use atlas_runtime::{DraftPolicy, DraftStats};
use gen_cases::{
    Turn, check, check_adaptive, check_at, check_limited, check_split_undo, conversation,
    conversation_at, deep, filler, mixed, mixed_one, mixed_two, plain_picks, right, wrong,
};

#[test]
#[ignore = "needs ROCm"]
fn rocm_drafting_equals_plain_generation() {
    for hidden in [8, 32] {
        let f = draft_fixture(hidden);
        let make = || runtime(&f.root, Summation::Sequential).with_prompt_chunk(3);
        let long = filler(5, 11);
        let turns = [Turn::new(&PROMPT, 14), Turn::new(&long, 13)];
        for hook in [None, Some(right as _), Some(wrong as _), Some(mixed as _)] {
            let _ = check(&make, &turns, false, 0.0, hook);
        }
        for hook in [right, wrong, mixed] {
            let _ = conversation(&make, hook, (None, None));
        }
        let picks = plain_picks(&mut make(), &filler(1, 9), 7);
        let stats = conversation(&make, right, (Some(picks[1]), None));
        assert!(stats[0].drafted > 0);
        let stats = conversation(&make, right, (None, Some(2)));
        assert_eq!(stats[0].rollbacks, 1);
    }
}

#[test]
#[ignore = "needs ROCm"]
fn rocm_split_walks_undo_to_any_kept_row() {
    for hidden in [8, 32] {
        let f = draft_fixture(hidden);
        let make = || runtime(&f.root, Summation::Sequential);
        for rows in [2, 3, 4] {
            check_split_undo(&make, rows);
        }
    }
}

#[test]
#[ignore = "needs ROCm"]
fn rocm_chained_drafting_equals_plain_generation() {
    for hidden in [8, 32] {
        let f = draft_fixture(hidden);
        let make = || runtime(&f.root, Summation::Sequential).with_prompt_chunk(3);
        let long = filler(5, 11);
        let turns = [Turn::new(&PROMPT, 14), Turn::new(&long, 13)];
        for depth in 2..=3 {
            let hooks = [
                right as _,
                wrong as _,
                mixed as _,
                mixed_one as _,
                mixed_two as _,
            ];
            for hook in std::iter::once(None).chain(hooks.map(Some)) {
                let _ = check_at(&make, &turns, false, deep(depth), hook);
            }
            for p_min in [0.3, 2.0] {
                let policy = DraftPolicy {
                    tau: 0.0,
                    p_min,
                    depth,
                };
                let _ = check_at(&make, &turns, false, policy, None);
            }
            for hook in [right, wrong, mixed] {
                let _ = conversation_at(&make, hook, (None, None), deep(depth));
            }
            let picks = plain_picks(&mut make(), &filler(1, 9), 7);
            for stop in &picks[1..4] {
                let _ = conversation_at(&make, right, (Some(*stop), None), deep(depth));
            }
            for limit in 1..=4 {
                let _ = conversation_at(&make, right, (None, Some(limit)), deep(depth));
            }
        }
    }
}

#[test]
#[ignore = "needs ROCm"]
fn rocm_adaptive_drafting_equals_plain_generation_and_repeats_alike() {
    for hidden in [8, 32] {
        let f = draft_fixture(hidden);
        let make = || runtime(&f.root, Summation::Sequential).with_prompt_chunk(3);
        let long = filler(5, 11);
        let turns = [Turn::new(&PROMPT, 14), Turn::new(&long, 13)];
        for depth in 1..=3 {
            let adaptive = total(&check_adaptive(&make, &turns, depth, None));
            let fixed = total(&check_at(&make, &turns, false, deep(depth), None));
            assert!(adaptive.trunk_walks > 0 && fixed.drafted > 0);
            assert!(
                adaptive.drafted < fixed.drafted,
                "the head's low confidence must withhold drafts the fixed policy makes"
            );
            assert_ne!(adaptive.walks_by_drafts, fixed.walks_by_drafts);
            let hooked = total(&check_adaptive(&make, &turns, depth, Some(mixed as _)));
            assert!(hooked.drafted > 0 && hooked.accepted > 0);
        }
    }
}

#[test]
#[ignore = "needs ROCm"]
fn rocm_drafting_with_a_limited_head_equals_plain_generation() {
    let f = draft_fixture(8);
    let make = || runtime(&f.root, Summation::Sequential).with_prompt_chunk(3);
    let long = filler(4, 13);
    let turns = [Turn::new(&PROMPT, 9), Turn::new(&long, 12)];
    for subset in [vec![6], vec![14, 2, 9], (0..16).collect::<Vec<u64>>()] {
        for depth in 1..=3 {
            let stats = total(&check_limited(&make, &turns, &subset, deep(depth)));
            assert!(stats.drafted > 0);
        }
    }
}

fn total(stats: &[DraftStats]) -> DraftStats {
    stats.iter().fold(DraftStats::default(), |mut sum, s| {
        sum.add(s);
        sum
    })
}

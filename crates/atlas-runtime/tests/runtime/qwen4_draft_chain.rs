//! Chained drafting on the CPU backend: up to three drafted rows per trunk
//! walk, each from the head's own streams for the row before it, equals
//! plain greedy generation however the drafts and the generation end.

use atlas_runtime::{DraftPolicy, DraftStats};

use super::qwen4_draft_cases::{PROMPT, draft_fixture};
use super::qwen4_draft_gen::{make, total};
use super::qwen4_draft_gen_cases::{
    Turn, check_at, conversation_at, deep, filler, mixed, mixed_one, mixed_two, plain_picks, right,
    wrong,
};

/// Drafted rows add up to accepted and undone ones, depth by depth.
fn consistent(stats: &DraftStats, depth: u32) {
    assert_eq!(stats.accepted + stats.rollbacks, stats.drafted);
    assert_eq!(stats.drafted_by_depth.iter().sum::<u64>(), stats.drafted);
    assert_eq!(stats.accepted_by_depth.iter().sum::<u64>(), stats.accepted);
    assert_eq!(stats.walks_by_drafts.iter().sum::<u64>(), stats.trunk_walks);
    assert_eq!(
        stats.walks_by_emitted.iter().sum::<u64>(),
        stats.trunk_walks
    );
    let deepest = usize::try_from(depth).unwrap_or(3);
    assert!(stats.drafted_by_depth[deepest..].iter().all(|&n| n == 0));
    assert!(stats.walks_by_drafts[deepest + 1..].iter().all(|&n| n == 0));
}

#[test]
fn chained_drafting_equals_plain_generation_at_every_depth_and_threshold() {
    let f = draft_fixture(8);
    let long = filler(4, 13);
    let turns = [Turn::new(&PROMPT, 9), Turn::new(&long, 12)];
    for chunk in [1, 4] {
        for depth in 1..=3 {
            for (tau, p_min) in [(0.0, 0.0), (0.0, 0.3), (0.3, 0.3), (0.0, 2.0)] {
                let policy = DraftPolicy { tau, p_min, depth };
                let stats = total(&check_at(
                    &make(&f.root, chunk),
                    &turns,
                    false,
                    policy,
                    None,
                ));
                consistent(&stats, depth);
                if p_min > 1.0 {
                    assert_eq!(stats.drafted_by_depth[1], 0, "p_min {p_min} drafts deeper");
                }
            }
        }
    }
}

#[test]
fn accepted_chains_emit_up_to_depth_plus_one_steps_per_walk() {
    let f = draft_fixture(8);
    let turns = [Turn::new(&PROMPT, 9)];
    for depth in 1..=3_u32 {
        let stats = total(&check_at(
            &make(&f.root, 2),
            &turns,
            false,
            deep(depth),
            Some(right),
        ));
        consistent(&stats, depth);
        assert_eq!(stats.rollbacks, 0);
        // From the prompt's last row on, nine tokens in walks of depth + 1 rows.
        let walks = 9_u64.div_ceil(u64::from(depth) + 1);
        assert_eq!(stats.trunk_walks, walks, "depth {depth}");
        assert_eq!(stats.drafted, 9 - walks, "depth {depth}");
    }
}

#[test]
fn rejected_chains_undo_from_every_slot() {
    let f = draft_fixture(8);
    let long = filler(5, 11);
    let turns = [Turn::new(&PROMPT, 14), Turn::new(&long, 13)];
    for depth in 2..=3 {
        let stats = total(&check_at(
            &make(&f.root, 3),
            &turns,
            false,
            deep(depth),
            Some(wrong),
        ));
        consistent(&stats, depth);
        assert_eq!(stats.accepted, 0);
        // The first drafted row is rejected in every walk.
        let mut rejected = [0_u64; 3];
        for hook in [mixed, mixed_one, mixed_two] {
            let chain = check_at(&make(&f.root, 3), &turns, false, deep(depth), Some(hook));
            let stats = total(&chain);
            consistent(&stats, depth);
            for (slot, count) in rejected.iter_mut().enumerate() {
                let undone = stats.drafted_by_depth[slot] - stats.accepted_by_depth[slot];
                *count += undone;
            }
        }
        let deepest = usize::try_from(depth).unwrap_or(3);
        assert!(rejected[..deepest].iter().all(|&n| n > 0), "{rejected:?}");
    }
}

#[test]
fn a_stop_token_or_limit_inside_a_chained_walk_ends_it_there() {
    let f = draft_fixture(8);
    let first = filler(1, 9);
    let picks = plain_picks(&mut make(&f.root, 4)(), &first, 9);
    for depth in 2..=3 {
        for index in 1..picks.len() {
            if picks[..index].contains(&picks[index]) {
                continue;
            }
            let turn = Turn {
                stop_token: Some(picks[index]),
                ..Turn::new(&first, 9)
            };
            for hook in [None, Some(right as _)] {
                let stats = check_at(&make(&f.root, 4), &[turn], false, deep(depth), hook);
                consistent(&total(&stats), depth);
            }
        }
        for count in 1..=9 {
            let limited = [Turn::new(&first, count)];
            let after = [Turn {
                stop_after: Some(usize::try_from(count).unwrap_or(1)),
                ..Turn::new(&first, 9)
            }];
            for turns in [&limited, &after] {
                let stats = check_at(&make(&f.root, 4), turns, false, deep(depth), Some(right));
                consistent(&total(&stats), depth);
            }
        }
    }
}

#[test]
fn held_state_after_chained_drafting_serves_every_reuse_turn() {
    let f = draft_fixture(8);
    for depth in 2..=3 {
        for hook in [right, wrong, mixed, mixed_one] {
            let stats = total(&conversation_at(
                &make(&f.root, 4),
                hook,
                (None, None),
                deep(depth),
            ));
            consistent(&stats, depth);
            assert!(stats.drafted > 0);
        }
        let stats = conversation_at(&make(&f.root, 4), right, (None, Some(2)), deep(depth));
        consistent(&total(&stats), depth);
    }
}

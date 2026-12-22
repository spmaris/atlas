//! The Qwen4 draft head on the CPU backend: equal to the oracle row by row
//! and in multi-row calls, and the trunk unchanged with drafting on.

use atlas_backend_cpu::ReferenceFaultPlan;
use atlas_core::{TokenId, TokenPosition};
use atlas_runtime::{DraftVocabularyError, RuntimeError, select_next_token};
use atlas_testkit::ok;

use super::qwen4_draft_cases::{
    CAPACITY, PROMPT, check_head, check_limited_pick, check_pick, draft_fixture, head_run,
};
use super::qwen4_synthetic::{BIG, Rt, runtime};

fn make(root: &std::path::Path) -> impl Fn() -> Rt + '_ {
    move || runtime(root, BIG, ReferenceFaultPlan::new()).0
}

#[test]
fn draft_head_logits_equal_the_oracle_in_every_call_pattern() {
    for hidden in [8, 32] {
        let f = draft_fixture(hidden);
        check_head(&make(&f.root), &f.view, 9);
    }
}

/// Token-by-token trunk logits of the prompt and `steps` greedy tokens.
fn trunk_logits(rt: &mut Rt, steps: usize) -> Vec<Vec<f32>> {
    let mut state = ok(rt.new_qwen4_state(CAPACITY));
    let mut all = Vec::new();
    let mut input = TokenId::new(PROMPT[0]);
    for position in 0..PROMPT.len() + steps {
        if let Some(id) = PROMPT.get(position) {
            input = TokenId::new(*id);
        }
        let logits = ok(rt.run_qwen4_token(input, TokenPosition::new(position as u64), &mut state));
        input = ok(select_next_token(&logits));
        all.push(logits);
    }
    ok(rt.release_qwen4_state(state));
    all
}

#[test]
fn the_trunk_with_drafting_on_equals_drafting_off() {
    let f = draft_fixture(8);
    let off = trunk_logits(&mut make(&f.root)(), 6);
    let mut on = make(&f.root)();
    ok(on.enable_qwen4_draft());
    let bits = |all: &[Vec<f32>]| -> Vec<Vec<u32>> {
        all.iter()
            .map(|l| l.iter().map(|v| v.to_bits()).collect())
            .collect()
    };
    assert_eq!(bits(&trunk_logits(&mut on, 6)), bits(&off));
    let run = head_run(&mut on, 6, &[1]);
    let picks: Vec<u64> = off
        .iter()
        .skip(PROMPT.len() - 1)
        .map(|l| ok(select_next_token(l)).value())
        .collect();
    assert_eq!(run.picks[PROMPT.len() - 1..], picks[..]);
}

#[test]
fn prompt_chunks_keep_the_same_streams_as_greedy_rows() {
    let f = draft_fixture(8);
    let mut rt = make(&f.root)();
    let run = head_run(&mut rt, 0, &[1]);
    let mut state = ok(rt.new_qwen4_state(CAPACITY));
    let prompt: Vec<TokenId> = PROMPT.iter().map(|id| TokenId::new(*id)).collect();
    let mut kept = ok(rt.run_qwen4_prompt_chunk_kept(&prompt[..2], &mut state));
    kept.extend(ok(rt.run_qwen4_prompt_chunk_kept(&prompt[2..], &mut state)));
    let hidden: Vec<Vec<f32>> = kept
        .iter()
        .map(|h| ok(rt.read_qwen4_hidden(h, &mut state)))
        .collect();
    for h in kept {
        state.recycle_hidden(h);
    }
    assert_eq!(state.position(), PROMPT.len() as u64);
    ok(rt.release_qwen4_state(state));
    let bits = |rows: &[Vec<f32>]| -> Vec<Vec<u32>> {
        rows.iter()
            .map(|r| r.iter().map(|v| v.to_bits()).collect())
            .collect()
    };
    assert_eq!(bits(&hidden), bits(&run.hidden[..PROMPT.len()]));
}

#[test]
fn a_state_without_drafting_refuses_the_head() {
    let f = draft_fixture(8);
    let mut rt = make(&f.root)();
    let mut plain = ok(rt.new_qwen4_state(CAPACITY));
    assert_eq!(plain.draft_position(), None);
    let prompt = [TokenId::new(PROMPT[0])];
    ok(rt.enable_qwen4_draft());
    let mut state = ok(rt.new_qwen4_state(CAPACITY));
    let (_, kept) = ok(rt.run_qwen4_greedy_rows_kept(&prompt, &mut state));
    let rows = kept.into_iter().map(|h| (h, TokenId::new(1))).collect();
    assert!(matches!(
        rt.run_qwen4_draft_rows(rows, &mut plain),
        Err(RuntimeError::ForwardContract)
    ));
    ok(rt.release_qwen4_state(plain));
    ok(rt.release_qwen4_state(state));
}

#[test]
fn the_device_pick_of_the_head_equals_its_top_logit() {
    for hidden in [8, 32] {
        let f = draft_fixture(hidden);
        check_pick(&make(&f.root));
    }
}

#[test]
fn a_limited_head_picks_the_top_of_its_subset() {
    for hidden in [8, 32] {
        let f = draft_fixture(hidden);
        check_limited_pick(&make(&f.root));
    }
}

#[test]
fn a_bad_draft_vocabulary_is_refused() {
    let f = draft_fixture(8);
    let mut rt = make(&f.root)();
    let list = |ids: &[u64]| ids.iter().map(|id| TokenId::new(*id)).collect::<Vec<_>>();
    let mut refused = |ids: &[u64]| match rt.limit_qwen4_draft_vocabulary(&list(ids)) {
        Err(RuntimeError::DraftVocabulary(error)) => Some(error),
        _ => None,
    };
    assert_eq!(
        refused(&[1]),
        Some(DraftVocabularyError::DraftingNotEnabled)
    );
    ok(rt.enable_qwen4_draft());
    let mut refused = |ids: &[u64]| match rt.limit_qwen4_draft_vocabulary(&list(ids)) {
        Err(RuntimeError::DraftVocabulary(error)) => Some(error),
        _ => None,
    };
    assert_eq!(refused(&[]), Some(DraftVocabularyError::Empty));
    assert_eq!(
        refused(&[3, 16]),
        Some(DraftVocabularyError::TokenOutOfRange {
            token: 16,
            vocabulary: 16
        })
    );
    assert_eq!(refused(&[3, 4]), None);
    assert_eq!(refused(&[3, 4]), Some(DraftVocabularyError::AlreadySet));
}

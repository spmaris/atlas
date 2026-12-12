//! The Qwen4 draft head on ROCm equals the oracle bit for bit, row by row and
//! in multi-row calls (ignored: needs ROCm).

use atlas_core::{Summation, TokenId, TokenPosition};
use atlas_runtime::select_next_token;
use atlas_testkit::ok;

use super::qwen4_reuse::runtime;
#[path = "../runtime/qwen4_draft_cases.rs"]
pub(super) mod cases;
use cases::{check_head, check_pick, draft_fixture, head_run};

#[test]
#[ignore = "needs ROCm"]
fn rocm_draft_head_logits_equal_the_oracle_in_every_call_pattern() {
    for hidden in [8, 32] {
        let f = draft_fixture(hidden);
        let make = || runtime(&f.root, Summation::Sequential);
        check_head(&make, &f.view, 9);
    }
}

#[test]
#[ignore = "needs ROCm"]
fn rocm_device_pick_of_the_head_equals_its_top_logit() {
    for hidden in [8, 32] {
        let f = draft_fixture(hidden);
        check_pick(&|| runtime(&f.root, Summation::Sequential));
    }
}

#[test]
#[ignore = "needs ROCm"]
fn rocm_trunk_picks_with_drafting_on_equal_drafting_off() {
    let f = draft_fixture(8);
    let on = head_run(&mut runtime(&f.root, Summation::Sequential), 6, &[1]);
    let mut off = runtime(&f.root, Summation::Sequential);
    let mut state = ok(off.new_qwen4_state(cases::CAPACITY));
    let mut picks = Vec::new();
    let mut input = TokenId::new(cases::PROMPT[0]);
    for position in 0..cases::PROMPT.len() + 6 {
        if let Some(id) = cases::PROMPT.get(position) {
            input = TokenId::new(*id);
        }
        let logits =
            ok(off.run_qwen4_token(input, TokenPosition::new(position as u64), &mut state));
        input = ok(select_next_token(&logits));
        picks.push(input.value());
    }
    ok(off.release_qwen4_state(state));
    assert_eq!(on.picks, picks);
}

//! The Qwen4 draft head on ROCm equals the oracle bit for bit, row by row and
//! in multi-row calls (ignored: needs ROCm).

use atlas_core::{Summation, TokenId, TokenPosition};
use atlas_runtime::select_next_token;
use atlas_testkit::ok;

use std::sync::PoisonError;

use super::qwen4_reuse::runtime;
use super::qwen4_streams_real::{DEVICE, root, runtime as real_runtime};
#[path = "../runtime/qwen4_draft_cases.rs"]
pub(super) mod cases;
use cases::{check_head, check_limited_pick, check_pick, draft_fixture, head_run};

#[test]
#[ignore = "needs ROCm"]
fn rocm_draft_head_logits_equal_the_oracle_in_every_call_pattern() {
    for hidden in [8, 32] {
        let f = draft_fixture(hidden);
        let make = || runtime(&f.root, Summation::Sequential);
        check_head(&make, &f.view, 9);
    }
}

/// Parallel summation needs a packed checkpoint, so the batched head (draft
/// input, BF16 experts and shared tail in row calls) is checked on the real
/// pack: every multi-row call's logits equal the single-row call's bit for bit.
#[test]
#[ignore = "needs ROCm and the q4d8 pack; release"]
fn rocm_real_parallel_draft_head_rows_equal_single_rows() {
    let _device = DEVICE.lock().unwrap_or_else(PoisonError::into_inner);
    let pack = root("ATLAS_QWEN4_STOCK_ROOT", "Qwen4-35B-A3B-q4d8");
    let mut rt = real_runtime(&pack, Summation::Parallel);
    let single = head_run(&mut rt, 6, &[1]);
    for calls in [&[2][..], &[4], &[3, 1, 2]] {
        let multi = head_run(&mut rt, 6, calls);
        assert_eq!(multi.picks, single.picks, "calls {calls:?}");
        assert_eq!(multi.hidden, single.hidden, "calls {calls:?}");
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let mut compared = 0;
        for (row, (m, s)) in multi.logits.iter().zip(&single.logits).enumerate() {
            let Some(m) = m else { continue };
            assert_eq!(
                Some(bits(m)),
                s.as_deref().map(bits),
                "calls {calls:?} row {row}"
            );
            compared += 1;
        }
        assert!(compared > 0, "calls {calls:?}");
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
fn rocm_limited_head_picks_the_top_of_its_subset() {
    for hidden in [8, 32] {
        let f = draft_fixture(hidden);
        check_limited_pick(&|| runtime(&f.root, Summation::Sequential));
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

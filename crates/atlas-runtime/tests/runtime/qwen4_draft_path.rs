//! A one-row draft-head call runs its sparse experts through the batched
//! path, and gets the bits the multi-row calls and the oracle get.

use atlas_backend::NumericalPrimitive;
use atlas_backend_cpu::{ReferenceFaultPlan, ReferenceOperation};
use atlas_core::TokenId;
use atlas_testkit::ok;

use super::qwen4_draft_cases::{
    CAPACITY, PROMPT, draft_fixture, first_mismatch, head_run, oracle_head,
};
use super::qwen4_synthetic::{BIG, Rt, runtime};

fn make(root: &std::path::Path) -> Rt {
    runtime(root, BIG, ReferenceFaultPlan::new()).0
}

/// The longest run of consecutive linear calls, other numerical calls ending a run in one one-row head call.
/// The batched experts issue every (expert, gate/up) slice in one run of eight
/// (top-2 experts, two slices each, plus the router's); one expert at a time
/// never has more than six in a row.
fn longest_linear_run(root: &std::path::Path) -> usize {
    let mut rt = make(root);
    ok(rt.enable_qwen4_draft());
    let mut state = ok(rt.new_qwen4_state(CAPACITY));
    let prompt: Vec<TokenId> = PROMPT.iter().map(|id| TokenId::new(*id)).collect();
    let kept = ok(rt.run_qwen4_prompt_chunk_kept(&prompt, &mut state));
    let mut rows = kept.into_iter().zip(prompt[1..].iter().copied());
    let Some(one) = rows.next() else {
        panic!("the prompt has rows");
    };
    for (hidden, _) in rows {
        state.recycle_hidden(hidden);
    }
    let probe = rt.device_memory().probe();
    let before = ok(probe.timeline()).len();
    ok(rt.run_qwen4_draft_rows(vec![one], &mut state));
    let (mut longest, mut run) = (0, 0);
    for event in &ok(probe.timeline())[before..] {
        match event.operation() {
            ReferenceOperation::Numerical {
                primitive: NumericalPrimitive::SequentialLinear,
                ..
            } => run += 1,
            ReferenceOperation::Numerical { .. } => run = 0,
            _ => {}
        }
        longest = longest.max(run);
    }
    ok(rt.release_qwen4_state(state));
    longest
}

#[test]
fn a_one_row_head_call_batches_its_experts() {
    let f = draft_fixture(8);
    assert!(longest_linear_run(&f.root) >= 8);
}

#[test]
fn a_one_row_head_call_has_the_bits_of_multi_row_calls_and_the_oracle() {
    for hidden in [8, 32] {
        let f = draft_fixture(hidden);
        let single = head_run(&mut make(&f.root), 6, &[1]);
        let oracle = oracle_head(&f.view, &single);
        assert_eq!(first_mismatch(&single.logits, &oracle), None, "vs oracle");
        for calls in [&[2][..], &[3], &[5]] {
            let multi = head_run(&mut make(&f.root), 6, calls);
            let kept: Vec<Option<Vec<f32>>> = single
                .logits
                .iter()
                .zip(&multi.logits)
                .map(|(one, many)| many.as_ref().and(one.clone()))
                .collect();
            assert!(kept.iter().any(Option::is_some));
            let bits = |l: &Option<Vec<f32>>| -> Option<Vec<u32>> {
                l.as_ref().map(|l| l.iter().map(|v| v.to_bits()).collect())
            };
            let want: Vec<_> = kept.iter().map(bits).collect();
            let got: Vec<_> = multi.logits.iter().map(bits).collect();
            assert_eq!(got, want, "hidden {hidden}, calls {calls:?}");
        }
    }
}

//! Logits digests are opt-in; without them a Qwen4 decode emits no digest and
//! the same tokens and logits.

use atlas_backend_cpu::ReferenceFaultPlan;
use atlas_core::{ExecutionTraceId, TokenId};
use atlas_runtime::{GenerationOutcome, GenerationRequest};
use atlas_testkit::ok;
use atlas_testkit::qwen4_fixture::tiny_config_json;

use super::qwen4_draft_cases::{PROMPT, draft_fixture};
use super::qwen4_synthetic::{BIG, fixture, runtime};

fn request(digests: bool) -> GenerationRequest {
    GenerationRequest::from_prompt(
        ExecutionTraceId::new(0),
        PROMPT.iter().map(|id| TokenId::new(*id)).collect(),
        9,
    )
    .with_logits_digests(digests)
}

fn assert_off_equals_on(off: &GenerationOutcome, on: &GenerationOutcome) {
    assert_eq!(off.tokens(), on.tokens());
    assert_eq!(off.steps().len(), on.steps().len());
    for (a, b) in off.steps().iter().zip(on.steps()) {
        assert_eq!(a.logits_digest(), None);
        assert!(b.logits_digest().is_some());
        assert_eq!(a.selected_token(), b.selected_token());
        assert_eq!(a.selected_logit().to_bits(), b.selected_logit().to_bits());
    }
}

#[test]
fn requests_ask_for_no_digests_unless_told() {
    assert!(
        !GenerationRequest::from_prompt(ExecutionTraceId::new(0), Vec::new(), 1).logits_digests()
    );
    assert!(request(true).logits_digests());
}

#[test]
fn plain_generation_without_digests_picks_the_same_tokens() {
    let f = fixture(&tiny_config_json());
    let (mut rt, _) = runtime(&f.root, BIG, ReferenceFaultPlan::new());
    let on = ok(rt.generate(request(true)));
    let off = ok(rt.generate(request(false)));
    assert_off_equals_on(&off, &on);
}

#[test]
fn drafting_without_digests_picks_the_same_tokens() {
    let f = draft_fixture(8);
    let (mut rt, _) = runtime(&f.root, BIG, ReferenceFaultPlan::new());
    ok(rt.enable_qwen4_draft());
    let plain = ok(rt.generate(request(true)));
    for tau in [0.0, 0.5] {
        let on = ok(rt.generate(request(true).with_draft(tau)));
        let off = ok(rt.generate(request(false).with_draft(tau)));
        assert!(rt.qwen4_draft_stats().is_some());
        assert_off_equals_on(&off, &on);
        assert_eq!(on.tokens(), plain.tokens());
    }
}

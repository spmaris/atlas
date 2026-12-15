use atlas_backend_cpu::ReferenceFaultPlan;
use atlas_core::{ExecutionTraceId, TokenId, TokenPosition};
use atlas_runtime::{
    GenerationControl, GenerationObserver, GenerationOutcome, GenerationRequest, GenerationStep,
    GenerationStopReason,
};
use atlas_testkit::ok;

use crate::generation_synthetic::{
    ACTIVATIONS, INITIAL, KV_ROW_BYTES, TRACE, assert_clean, runtime_with, varied_head_weights,
};

const PROMPT: usize = 150;
const AFTER: u64 = 4;

fn legacy(count: u64) -> GenerationOutcome {
    let weights = varied_head_weights();
    let (_dir, mut runtime) = runtime_with(
        Some(&weights),
        ACTIVATIONS,
        count * KV_ROW_BYTES,
        ReferenceFaultPlan::new(),
    );
    let request = GenerationRequest::new(
        ExecutionTraceId::new(TRACE),
        TokenId::new(INITIAL),
        TokenPosition::new(0),
        count,
    )
    .with_logits_digests(true);
    ok(runtime.generate(request))
}

/// The prompt the legacy run fed itself one token at a time.
fn fed_prompt(outcome: &GenerationOutcome) -> Vec<TokenId> {
    outcome.steps()[..PROMPT]
        .iter()
        .map(GenerationStep::input_token)
        .collect()
}

fn prompted(prompt: Vec<TokenId>) -> GenerationRequest {
    GenerationRequest::from_prompt(ExecutionTraceId::new(TRACE), prompt, AFTER + 1)
        .with_logits_digests(true)
}

fn kv_bytes() -> u64 {
    (PROMPT as u64 + AFTER) * KV_ROW_BYTES
}

fn assert_same_steps(expected: &[GenerationStep], actual: &[GenerationStep]) {
    assert_eq!(expected.len(), actual.len());
    for (x, y) in expected.iter().zip(actual) {
        assert_eq!(x.position(), y.position());
        assert_eq!(x.input_token(), y.input_token());
        assert_eq!(x.selected_token(), y.selected_token());
        assert_eq!(x.selected_logit().to_bits(), y.selected_logit().to_bits());
        assert_eq!(x.logits_digest(), y.logits_digest());
        assert_eq!(x.kv_committed_rows(), y.kv_committed_rows());
    }
}

#[test]
fn a_prompt_longer_than_one_chunk_continues_exactly_like_token_by_token_generation() {
    let reference = legacy(PROMPT as u64 + AFTER);
    let prompt = fed_prompt(&reference);
    let distinct: std::collections::BTreeSet<_> = prompt.iter().collect();
    assert!(distinct.len() > 1, "the fixture must vary its tokens");
    let weights = varied_head_weights();
    let (_dir, mut runtime) = runtime_with(
        Some(&weights),
        ACTIVATIONS,
        kv_bytes(),
        ReferenceFaultPlan::new(),
    );
    let outcome = ok(runtime.generate(prompted(prompt)));
    assert_eq!(outcome.prompt_tokens(), PROMPT as u64);
    assert_eq!(outcome.stop_reason(), GenerationStopReason::TokenLimit);
    assert_same_steps(&reference.steps()[PROMPT - 1..], outcome.steps());
    assert_clean(&runtime);
}

struct StopAt {
    polled: Vec<u64>,
    stop_at: u64,
}

impl GenerationObserver for StopAt {
    fn generated(&mut self, _step: &GenerationStep) -> GenerationControl {
        GenerationControl::Continue
    }

    fn prompt_token(&mut self, position: u64) -> GenerationControl {
        self.polled.push(position);
        if position == self.stop_at {
            GenerationControl::Stop
        } else {
            GenerationControl::Continue
        }
    }
}

#[test]
fn a_stop_in_a_later_chunk_ends_prefill_and_the_runtime_stays_reusable() {
    let reference = legacy(PROMPT as u64 + AFTER);
    let prompt = fed_prompt(&reference);
    let weights = varied_head_weights();
    let (_dir, mut runtime) = runtime_with(
        Some(&weights),
        ACTIVATIONS,
        kv_bytes(),
        ReferenceFaultPlan::new(),
    );
    for stop_at in [3_u64, 70, 140] {
        let mut observer = StopAt {
            polled: Vec::new(),
            stop_at,
        };
        let stopped = ok(runtime.generate_observed(prompted(prompt.clone()), &mut observer));
        assert_eq!(stopped.stop_reason(), GenerationStopReason::Observer);
        assert!(stopped.steps().is_empty());
        assert_eq!(observer.polled, (0..=stop_at).collect::<Vec<u64>>());
        assert_clean(&runtime);
    }
    let outcome = ok(runtime.generate(prompted(prompt)));
    assert_same_steps(&reference.steps()[PROMPT - 1..], outcome.steps());
    assert_clean(&runtime);
}

#[test]
fn a_backend_failure_inside_a_chunk_leaves_the_runtime_clean_and_reusable() {
    let reference = legacy(PROMPT as u64 + AFTER);
    let prompt = fed_prompt(&reference);
    let weights = varied_head_weights();
    let mut failed = 0;
    for call in [5_u64, 40, 200, 700] {
        let faults = ReferenceFaultPlan::new().fail_execute_linear_on_call(call);
        let (_dir, mut runtime) = runtime_with(Some(&weights), ACTIVATIONS, kv_bytes(), faults);
        if runtime.generate(prompted(prompt.clone())).is_err() {
            failed += 1;
        }
        assert_clean(&runtime);
        let outcome = ok(runtime.generate(prompted(prompt.clone())));
        assert_same_steps(&reference.steps()[PROMPT - 1..], outcome.steps());
        assert_clean(&runtime);
    }
    assert!(failed > 0, "no fault landed inside the prompt");
}

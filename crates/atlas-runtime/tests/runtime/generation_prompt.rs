use atlas_backend_cpu::ReferenceFaultPlan;
use atlas_core::{ExecutionTraceId, TokenId, TokenPosition};
use atlas_runtime::{
    GenerationControl, GenerationError, GenerationObserver, GenerationRequest, GenerationStep,
    GenerationStopReason, RuntimeError,
};
use atlas_testkit::ok;

use crate::generation_synthetic::{
    ACTIVATIONS, INITIAL, KV_ROW_BYTES, TRACE, assert_clean, memory_events, runtime_with,
    varied_head_weights,
};

fn prompt_request(prompt: &[u64], count: u64) -> GenerationRequest {
    GenerationRequest::from_prompt(
        ExecutionTraceId::new(TRACE),
        prompt.iter().copied().map(TokenId::new).collect(),
        count,
    )
    .with_logits_digests(true)
}

fn legacy_request(count: u64) -> GenerationRequest {
    GenerationRequest::new(
        ExecutionTraceId::new(TRACE),
        TokenId::new(INITIAL),
        TokenPosition::new(0),
        count,
    )
    .with_logits_digests(true)
}

#[derive(Default)]
struct Recorder {
    seen: Vec<(u64, u64, u64)>,
    stop_at_call: Option<usize>,
}

impl GenerationObserver for Recorder {
    fn generated(&mut self, step: &GenerationStep) -> GenerationControl {
        self.seen.push((
            step.position().value(),
            step.input_token().value(),
            step.selected_token().value(),
        ));
        if self.stop_at_call == Some(self.seen.len()) {
            GenerationControl::Stop
        } else {
            GenerationControl::Continue
        }
    }
}

#[test]
fn a_one_token_prompt_equals_the_legacy_request_bit_for_bit() {
    let weights = varied_head_weights();
    let count = 6;
    let (_dir, mut legacy) = runtime_with(
        Some(&weights),
        ACTIVATIONS,
        count * KV_ROW_BYTES,
        ReferenceFaultPlan::new(),
    );
    let (_dir2, mut prompted) = runtime_with(
        Some(&weights),
        ACTIVATIONS,
        count * KV_ROW_BYTES,
        ReferenceFaultPlan::new(),
    );
    let a = ok(legacy.generate(legacy_request(count)));
    let b = ok(prompted.generate(prompt_request(&[INITIAL], count)));
    assert_eq!(a.tokens(), b.tokens());
    assert_eq!(a.steps().len(), b.steps().len());
    for (x, y) in a.steps().iter().zip(b.steps()) {
        assert_eq!(x.input_token(), y.input_token());
        assert_eq!(x.position(), y.position());
        assert_eq!(x.selected_logit().to_bits(), y.selected_logit().to_bits());
        assert_eq!(x.logits_digest(), y.logits_digest());
        assert_eq!(x.kv_committed_rows(), y.kv_committed_rows());
    }
    assert_eq!(a.kv_cache_bytes(), b.kv_cache_bytes());
    assert_eq!(b.prompt_tokens(), 1);
    assert_eq!(b.stop_reason(), GenerationStopReason::TokenLimit);
    assert_eq!(a.prompt_tokens(), 1);
    assert_clean(&prompted);
}

#[test]
fn a_multi_token_prompt_prefills_in_order_and_generates_from_the_last_prompt_token() {
    let weights = varied_head_weights();
    let (_dir, mut runtime) = runtime_with(
        Some(&weights),
        ACTIVATIONS,
        8 * KV_ROW_BYTES,
        ReferenceFaultPlan::new(),
    );
    let prompt = [7_u64, 2, 9, 3];
    let outcome = ok(runtime.generate(prompt_request(&prompt, 3)));
    assert_eq!(outcome.prompt_tokens(), 4);
    assert_eq!(outcome.tokens().len(), 3);
    assert_eq!(outcome.steps().len(), 3);
    // The first generated step is the last prompt token at position 3; the
    // cache already holds the three earlier rows plus its own.
    assert_eq!(outcome.steps()[0].input_token(), TokenId::new(3));
    assert_eq!(outcome.steps()[0].position(), TokenPosition::new(3));
    assert_eq!(outcome.steps()[0].kv_committed_rows(), 4);
    assert_eq!(outcome.steps()[0].kv_capacity_rows(), 6);
    assert_eq!(outcome.steps()[1].position(), TokenPosition::new(4));
    assert_eq!(
        outcome.steps()[1].input_token(),
        outcome.steps()[0].selected_token()
    );
    assert_eq!(outcome.steps()[2].kv_committed_rows(), 6);
    assert_eq!(outcome.kv_cache_bytes(), 6 * KV_ROW_BYTES);
    assert!(outcome.prompt_nanoseconds() > 0);
    assert_clean(&runtime);
}

#[test]
fn the_stop_token_ends_the_loop_after_its_own_step_and_evicts_everything() {
    let weights = varied_head_weights();
    // The pinned sequence from initial token 3 is [5, 5, 5, 0, 5, 5]; token 0
    // first appears at step 3.
    let (_dir, mut runtime) = runtime_with(
        Some(&weights),
        ACTIVATIONS,
        6 * KV_ROW_BYTES,
        ReferenceFaultPlan::new(),
    );
    let outcome = ok(runtime.generate(legacy_request(6).with_stop_token(TokenId::new(0))));
    assert_eq!(
        outcome.tokens(),
        [5_u64, 5, 5, 0].map(TokenId::new).as_slice()
    );
    assert_eq!(outcome.steps().len(), 4);
    assert_eq!(outcome.stop_reason(), GenerationStopReason::StopToken);
    assert_eq!(outcome.tokens().last(), Some(&TokenId::new(0)));
    assert_eq!(runtime.kv_cache_store().resident_ids(), vec![]);
    assert_eq!(runtime.kv_cache_store().resident_bytes(), 0);
    assert_clean(&runtime);
}

#[test]
fn a_stop_token_never_selected_runs_to_the_token_limit() {
    let weights = varied_head_weights();
    let (_dir, mut runtime) = runtime_with(
        Some(&weights),
        ACTIVATIONS,
        6 * KV_ROW_BYTES,
        ReferenceFaultPlan::new(),
    );
    let outcome = ok(runtime.generate(legacy_request(6).with_stop_token(TokenId::new(10))));
    assert_eq!(outcome.tokens().len(), 6);
    assert_eq!(outcome.stop_reason(), GenerationStopReason::TokenLimit);
}

#[test]
fn the_observer_sees_every_generated_step_in_order_and_never_a_prompt_token() {
    let weights = varied_head_weights();
    let (_dir, mut runtime) = runtime_with(
        Some(&weights),
        ACTIVATIONS,
        8 * KV_ROW_BYTES,
        ReferenceFaultPlan::new(),
    );
    let mut recorder = Recorder::default();
    let outcome = ok(runtime.generate_observed(prompt_request(&[7, 2, 9], 4), &mut recorder));
    assert_eq!(recorder.seen.len(), 4);
    for (index, (seen, step)) in recorder.seen.iter().zip(outcome.steps()).enumerate() {
        assert_eq!(seen.0, step.position().value());
        assert_eq!(seen.1, step.input_token().value());
        assert_eq!(seen.2, step.selected_token().value());
        assert_eq!(seen.0, 2 + index as u64);
    }
    assert_eq!(outcome.stop_reason(), GenerationStopReason::TokenLimit);
}

#[test]
fn the_observer_can_stop_the_run_and_everything_is_evicted() {
    let weights = varied_head_weights();
    let (_dir, mut runtime) = runtime_with(
        Some(&weights),
        ACTIVATIONS,
        6 * KV_ROW_BYTES,
        ReferenceFaultPlan::new(),
    );
    let mut recorder = Recorder {
        stop_at_call: Some(2),
        ..Recorder::default()
    };
    let outcome = ok(runtime.generate_observed(legacy_request(6), &mut recorder));
    assert_eq!(recorder.seen.len(), 2);
    assert_eq!(outcome.tokens().len(), 2);
    assert_eq!(outcome.steps().len(), 2);
    assert_eq!(outcome.stop_reason(), GenerationStopReason::Observer);
    assert_clean(&runtime);
}

#[test]
fn the_new_refusals_precede_backend_work_and_leave_stores_untouched() {
    let (_dir, mut runtime) = runtime_with(
        None,
        ACTIVATIONS,
        4 * KV_ROW_BYTES,
        ReferenceFaultPlan::new(),
    );
    let before = memory_events(&runtime);
    let refused = [
        (prompt_request(&[], 2), "empty prompt"),
        (prompt_request(&[], 0), "empty prompt and zero count"),
        // 3 prompt tokens and 3 generated tokens need 5 rows; 4 fit.
        (prompt_request(&[1, 2, 3], 3), "kv capacity with prompt"),
        (prompt_request(&[1], 5), "kv capacity without prompt"),
    ];
    let mut kinds = Vec::new();
    for (generation, label) in refused {
        match runtime.generate(generation) {
            Err(RuntimeError::Generation(error)) => kinds.push(*error),
            other => panic!("{label}: expected a generation refusal, got {other:?}"),
        }
        assert_eq!(
            memory_events(&runtime),
            before,
            "{label} touched the backend"
        );
        assert_clean(&runtime);
        assert_eq!(runtime.kv_cache_store().quarantined_bytes(), 0);
    }
    assert!(matches!(kinds[0], GenerationError::EmptyPrompt));
    assert!(matches!(kinds[1], GenerationError::ZeroTokens));
    assert!(matches!(
        kinds[2],
        GenerationError::KvCapacity {
            requested: 640,
            available: 512
        }
    ));
    assert!(matches!(kinds[3], GenerationError::KvCapacity { .. }));
    // The capacity formula is prompt + count - 1: exactly 4 rows succeed.
    let outcome = ok(runtime.generate(prompt_request(&[1, 2, 3], 2)));
    assert_eq!(outcome.kv_cache_bytes(), 4 * KV_ROW_BYTES);
    assert_clean(&runtime);
}

struct PromptStopper {
    polled: Vec<u64>,
    stop_at: u64,
    generated: usize,
}

impl GenerationObserver for PromptStopper {
    fn generated(&mut self, _step: &GenerationStep) -> GenerationControl {
        self.generated += 1;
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
fn an_observer_stop_during_prefill_ends_the_run_before_any_generated_step() {
    let weights = varied_head_weights();
    // Positions 0..=3 are earlier prompt tokens, position 4 is the last one.
    for stop_at in [0_u64, 2, 4] {
        let (_dir, mut runtime) = runtime_with(
            Some(&weights),
            ACTIVATIONS,
            8 * KV_ROW_BYTES,
            ReferenceFaultPlan::new(),
        );
        let mut observer = PromptStopper {
            polled: Vec::new(),
            stop_at,
            generated: 0,
        };
        let outcome =
            ok(runtime.generate_observed(prompt_request(&[7, 2, 9, 4, 5], 3), &mut observer));
        assert_eq!(outcome.stop_reason(), GenerationStopReason::Observer);
        assert!(outcome.steps().is_empty());
        assert!(outcome.tokens().is_empty());
        assert_eq!(observer.generated, 0);
        assert_eq!(observer.polled, (0..=stop_at).collect::<Vec<u64>>());
        assert_clean(&runtime);
    }
}

#[test]
fn an_observer_that_never_stops_is_polled_for_every_prompt_token_once() {
    let weights = varied_head_weights();
    let (_dir, mut runtime) = runtime_with(
        Some(&weights),
        ACTIVATIONS,
        8 * KV_ROW_BYTES,
        ReferenceFaultPlan::new(),
    );
    let mut observer = PromptStopper {
        polled: Vec::new(),
        stop_at: u64::MAX,
        generated: 0,
    };
    let outcome = ok(runtime.generate_observed(prompt_request(&[7, 2, 9], 2), &mut observer));
    assert_eq!(observer.polled, vec![0, 1, 2]);
    assert_eq!(observer.generated, 2);
    assert_eq!(outcome.steps().len(), 2);
    assert_eq!(outcome.stop_reason(), GenerationStopReason::TokenLimit);
}

//! Generation with Engram layers on the CPU backend.

use atlas_backend_cpu::ReferenceDeviceMemory;
use atlas_core::{
    DynamicBlockFp8Ue8m0Policy, ExecutionTraceId, OutputRounding, QuantizedInputPolicy, TensorId,
    TokenId,
};
use atlas_runtime::{
    ActivationStoreCapacity, DeviceStoreCapacity, EngramError, GenerationControl, GenerationError,
    GenerationObserver, GenerationOutcome, GenerationRequest, GenerationStep, GenerationStopReason,
    HostStoreCapacity, KvCacheStoreCapacity, Runtime, RuntimeDeviceCapacity, RuntimeError,
};
use atlas_testkit::engram_fixture::{CLASS_OF_TOKEN, EngramTiny, LAYERS, engram_tiny};
use atlas_testkit::ok;

use super::indexed_generation::{Rt, SEED, assert_clean};

const PROMPT: usize = 90;

fn qat() -> QuantizedInputPolicy {
    QuantizedInputPolicy::DynamicBlockFp8Ue8m0(ok(DynamicBlockFp8Ue8m0Policy::new(
        128,
        64,
        OutputRounding::Bf16,
    )))
}

fn unclassed(tiny: &EngramTiny, policy: Option<QuantizedInputPolicy>, activations: u64) -> Rt {
    let index = tiny.index();
    let mut plan = tiny.plan(&index);
    if let Some(policy) = policy {
        plan = plan.with_quantized_input_policy(policy);
    }
    let capacity = ok(RuntimeDeviceCapacity::new(
        DeviceStoreCapacity::new(1 << 26),
        ActivationStoreCapacity::new(activations),
    ));
    ok(Runtime::new(
        plan,
        index,
        HostStoreCapacity::new(1 << 26),
        ok(capacity.with_kv_caches(KvCacheStoreCapacity::new(1 << 21))),
        ReferenceDeviceMemory::with_reported_capacity(1 << 28),
    ))
}

fn runtime(tiny: &EngramTiny, policy: Option<QuantizedInputPolicy>, activations: u64) -> Rt {
    ok(unclassed(tiny, policy, activations).with_token_classes(CLASS_OF_TOKEN.to_vec()))
}

/// Every token of the vocabulary, eos (1) and pad (2) included, in an order
/// that does not repeat with a short period.
fn prompt(length: usize) -> Vec<TokenId> {
    let mut state = 12_345_u64;
    (0..length)
        .map(|_| {
            state = (state * 1_103_515_245 + 12_345) % (1 << 31);
            TokenId::new((state >> 16) % 16)
        })
        .collect()
}

fn request(prompt: &[TokenId], count: u64) -> GenerationRequest {
    GenerationRequest::from_prompt(ExecutionTraceId::new(41), prompt.to_vec(), count)
        .with_logits_digests(true)
}

fn digests(outcome: &GenerationOutcome) -> Vec<(TokenId, Option<u64>)> {
    let steps = outcome.steps().iter();
    steps
        .map(|step| (step.selected_token(), step.logits_digest()))
        .collect()
}

#[test]
fn a_prompt_at_once_equals_token_by_token() {
    let tiny = engram_tiny(SEED);
    for policy in [None, Some(qat())] {
        // The run that feeds itself reads one token at a time from the start.
        let mut single = runtime(&tiny, policy, 1 << 20);
        let fed = ok(single.generate(request(&prompt(1), PROMPT as u64 + 4)));
        assert_clean(&single);
        let mut text = prompt(1);
        text.extend_from_slice(fed.tokens());
        for activations in [1 << 20, 120_000] {
            let mut chunked = runtime(&tiny, policy, activations);
            let outcome = ok(chunked.generate(request(&text[..PROMPT], 5)));
            assert_eq!(digests(&outcome), digests(&fed)[PROMPT - 1..]);
            assert_clean(&chunked);
        }
        // Mixed tokens: the whole prompt against a run that extends it by one
        // token at a time over kept caches.
        let text = prompt(PROMPT);
        let whole = ok(runtime(&tiny, policy, 1 << 20).generate(request(&text, 1)));
        let mut stepped = runtime(&tiny, policy, 1 << 20).with_sequence_reuse(PROMPT as u64 + 8);
        let mut last = None;
        for length in 1..=PROMPT {
            let outcome = ok(stepped.generate(request(&text[..length], 1)));
            assert_eq!(outcome.reused_prompt_tokens(), length as u64 - 1);
            last = Some(digests(&outcome));
        }
        assert_eq!(last, Some(digests(&whole)));
        ok(stepped.drop_retained_sequence());
        assert_clean(&stepped);
    }
}

#[test]
fn the_token_classes_reach_the_logits() {
    let tiny = engram_tiny(SEED);
    let text = prompt(20);
    let right = ok(runtime(&tiny, None, 1 << 20).generate(request(&text, 1)));
    let mut classes = CLASS_OF_TOKEN.to_vec();
    classes[text[18].value() as usize] = 12;
    let mut other = ok(unclassed(&tiny, None, 1 << 20).with_token_classes(classes));
    let changed = ok(other.generate(request(&text, 1)));
    assert_ne!(digests(&right), digests(&changed));
}

fn step_failure(result: Result<GenerationOutcome, RuntimeError>) -> RuntimeError {
    match result {
        Err(RuntimeError::Generation(error)) => match *error {
            GenerationError::StepFailed { primary, .. } => *primary,
            other => panic!("expected a failed step, received {other:?}"),
        },
        other => panic!("expected a generation error, received {other:?}"),
    }
}

#[test]
fn a_failed_table_read_is_reported_and_leaves_the_runtime_usable() {
    let tiny = engram_tiny(SEED);
    // The reads of a row's codes and scales race; the first to fail is reported.
    let first_table = ["weight", "scale"]
        .map(|part| TensorId::from_name(&format!("layers.{}.engram.embed.{part}", LAYERS[0])));
    let mut runtime = runtime(&tiny, None, 1 << 20);
    for length in [70, 1] {
        let text = prompt(length);
        // Loads every weight, so that afterwards only table rows are read.
        let expected = digests(&ok(runtime.generate(request(&text, 8))));
        let contents: Vec<_> = tiny
            .shards()
            .into_iter()
            .map(|path| (ok(std::fs::read(&path)), path))
            .collect();
        for (_, path) in &contents {
            ok(ok(std::fs::OpenOptions::new().write(true).open(path)).set_len(16));
        }
        match step_failure(runtime.generate(request(&text, 8))) {
            RuntimeError::Checkpoint { tensor, .. } => assert!(first_table.contains(&tensor)),
            other => panic!("expected a checkpoint error, received {other:?}"),
        }
        assert_clean(&runtime);
        for (bytes, path) in &contents {
            ok(std::fs::write(path, bytes));
        }
        let again = ok(runtime.generate(request(&text, 8)));
        assert_eq!(digests(&again), expected);
        assert_clean(&runtime);
    }
}

#[test]
fn a_run_without_token_classes_is_refused() {
    let tiny = engram_tiny(SEED);
    let mut runtime = unclassed(&tiny, None, 1 << 20);
    match step_failure(runtime.generate(request(&prompt(5), 1))) {
        RuntimeError::Engram(EngramError::MissingTokenClasses) => {}
        other => panic!("expected missing classes, received {other:?}"),
    }
    assert_clean(&runtime);
}

struct StopAt(u64);

impl GenerationObserver for StopAt {
    fn generated(&mut self, _step: &GenerationStep) -> GenerationControl {
        GenerationControl::Continue
    }

    fn prompt_token(&mut self, position: u64) -> GenerationControl {
        if position == self.0 {
            GenerationControl::Stop
        } else {
            GenerationControl::Continue
        }
    }
}

#[test]
fn a_stopped_prompt_leaves_no_rows_behind() {
    let tiny = engram_tiny(SEED);
    let text = prompt(PROMPT);
    let mut runtime = runtime(&tiny, None, 1 << 20);
    let stopped = ok(runtime.generate_observed(request(&text, 2), &mut StopAt(70)));
    assert_eq!(stopped.stop_reason(), GenerationStopReason::Observer);
    assert_clean(&runtime);
    let after = ok(runtime.generate(request(&text, 2)));
    let fresh = ok(self::runtime(&tiny, None, 1 << 20).generate(request(&text, 2)));
    assert_eq!(digests(&after), digests(&fresh));
}

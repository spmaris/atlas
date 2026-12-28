//! DeepSeek prompt reuse on the CPU backend: every turn of a conversation
//! that keeps its KV caches equals a fresh run of the same prompt.

use atlas_backend::NumericalPrimitive;
use atlas_backend_cpu::ReferenceFaultPlan;
use atlas_core::{ExecutionTraceId, TokenId};
use atlas_runtime::{
    GenerationOutcome, GenerationRequest, GenerationStopReason, RuntimeError, SamplingConfig,
    TokenSelection,
};
use atlas_testkit::deepseek_adapter_fixture::{
    AdapterTiny, adapter_tiny, adapter_tiny_compressor_only,
};
use atlas_testkit::ok;

use super::deepseek_v41_cases::StopAfter;
use super::indexed_generation::{Rt, SEED, assert_clean, runtime_for};

const CAPACITY: u64 = 64;
const VOCAB: u64 = 16;

/// How a turn's prompt follows the previous turn's prompt and output.
#[derive(Clone, Copy)]
enum Next {
    /// The previous prompt and every generated token, then `n` new tokens.
    Extend(u64),
    /// The previous prompt's first `d` tokens, then `n` different ones.
    Diverge(usize, u64),
    /// The previous prompt's first `k` tokens.
    Shorter(usize),
    /// Exactly the tokens the previous turn forwarded.
    Forwarded,
    /// `n` tokens sharing no first token with the previous prompt.
    Unrelated(u64),
}

fn filler(seed: u64, count: u64) -> Vec<u64> {
    (0..count)
        .map(|at| (seed * 7 + at * 5 + 3) % VOCAB)
        .collect()
}

fn request(prompt: &[u64], count: u64) -> GenerationRequest {
    let prompt = prompt.iter().copied().map(TokenId::new).collect();
    GenerationRequest::from_prompt(ExecutionTraceId::new(7101), prompt, count)
        .with_logits_digests(true)
}

fn next_prompt(next: Next, prompt: &[u64], tokens: &[TokenId], turn: u64) -> Vec<u64> {
    let generated = tokens.iter().map(|token| token.value());
    match next {
        Next::Extend(n) => {
            let mut out: Vec<u64> = prompt.iter().copied().chain(generated).collect();
            out.extend(filler(turn, n));
            out
        }
        Next::Diverge(d, n) => {
            let mut out = prompt[..d].to_vec();
            out.push((prompt[d] + 1) % VOCAB);
            out.extend(filler(turn, n - 1));
            out
        }
        Next::Shorter(k) => prompt[..k].to_vec(),
        Next::Forwarded => {
            let forwarded = generated.take(tokens.len() - 1);
            prompt.iter().copied().chain(forwarded).collect()
        }
        Next::Unrelated(n) => {
            let mut out = vec![(prompt[0] + 1) % VOCAB];
            out.extend(filler(turn + 11, n - 1));
            out
        }
    }
}

fn assert_same(turn: usize, got: &GenerationOutcome, fresh: &GenerationOutcome) {
    assert_eq!(got.tokens(), fresh.tokens(), "turn {turn}: tokens");
    assert_eq!(got.steps().len(), fresh.steps().len(), "turn {turn}: steps");
    for (a, b) in got.steps().iter().zip(fresh.steps()) {
        assert_eq!(a.logits_digest(), b.logits_digest(), "turn {turn}: digest");
        assert_eq!(
            a.selected_logit().to_bits(),
            b.selected_logit().to_bits(),
            "turn {turn}: logit"
        );
        assert_eq!(a.kv_committed_rows(), b.kv_committed_rows(), "turn {turn}");
    }
}

/// Runs the first prompt then every turn on one reusing runtime and on fresh
/// runtimes, asserting each pair equal; returns each turn's reused tokens.
/// With `poison`, the kept caches are cut to the expected reuse and every
/// row past it is filled with NaN before the next turn.
fn check(
    t: &AdapterTiny,
    capacity: u64,
    first: Vec<u64>,
    count: u64,
    turns: &[Next],
    poison: bool,
) -> Vec<u64> {
    let mut runtime = runtime_for(t, None, ReferenceFaultPlan::new()).with_sequence_reuse(capacity);
    let mut prompt = first;
    let mut reused = Vec::new();
    for turn in 0..=turns.len() {
        let got = ok(runtime.generate(request(&prompt, count)));
        let mut fresh_runtime = runtime_for(t, None, ReferenceFaultPlan::new());
        let fresh = ok(fresh_runtime.generate(request(&prompt, count)));
        assert_clean(&fresh_runtime);
        assert_eq!(fresh.reused_prompt_tokens(), 0);
        assert_same(turn, &got, &fresh);
        reused.push(got.reused_prompt_tokens());
        let forwarded = prompt.len() as u64 + count - 1;
        assert_eq!(runtime.retained_sequence_tokens(), forwarded, "turn {turn}");
        let Some(next) = turns.get(turn) else {
            break;
        };
        let following = next_prompt(*next, &prompt, got.tokens(), turn as u64);
        if poison {
            let mut ids: Vec<u64> = prompt.clone();
            ids.extend(got.tokens().iter().map(|token| token.value()));
            let shared = ids
                .iter()
                .zip(&following[..following.len() - 1])
                .take_while(|(a, b)| a == b)
                .count();
            ok(runtime.poison_retained_caches(shared as u64));
        }
        prompt = following;
    }
    ok(runtime.drop_retained_sequence());
    assert_eq!(runtime.retained_sequence_tokens(), 0);
    assert_clean(&runtime);
    reused
}

fn base() -> Vec<u64> {
    vec![3, 9, 1, 14, 6, 2, 11, 5, 8, 13]
}

const TURNS: [Next; 7] = [
    Next::Extend(3),
    Next::Diverge(13, 4),
    Next::Diverge(8, 5),
    Next::Shorter(6),
    Next::Forwarded,
    Next::Unrelated(7),
    Next::Extend(2),
];

/// Forwarded rows after each turn: 10+5=15 kept, 15+3=18 prompt (17 reused);
/// a divergence at 13 (not a group edge) then at 8 (a ratio-4 edge); a
/// shorter prompt; the forwarded ids; an unrelated prompt; a continuation.
const REUSED: [u64; 8] = [0, 14, 13, 8, 5, 9, 0, 11];

#[test]
fn every_reuse_case_on_the_indexed_model_equals_a_fresh_run() {
    let t = adapter_tiny(SEED);
    assert_eq!(check(&t, CAPACITY, base(), 5, &TURNS, false), REUSED);
}

#[test]
fn rows_past_the_reused_prefix_are_never_read() {
    let t = adapter_tiny(SEED);
    assert_eq!(check(&t, CAPACITY, base(), 5, &TURNS, true), REUSED);
}

#[test]
fn every_reuse_case_on_the_compressor_only_model_equals_a_fresh_run() {
    let t = adapter_tiny_compressor_only(SEED);
    let turns = [
        Next::Extend(4),
        Next::Diverge(16, 3),
        Next::Diverge(11, 6),
        Next::Forwarded,
    ];
    for poison in [false, true] {
        let reused = check(&t, CAPACITY, base(), 7, &turns, poison);
        assert_eq!(reused, [0, 16, 16, 11, 22]);
    }
}

#[test]
fn a_divergence_around_the_ratio_128_group_equals_a_fresh_run() {
    let t = adapter_tiny(SEED);
    let first = filler(5, 134);
    let turns = [
        Next::Diverge(130, 3),
        Next::Diverge(128, 4),
        Next::Diverge(127, 2),
    ];
    for poison in [false, true] {
        let reused = check(&t, 140, first.clone(), 3, &turns, poison);
        assert_eq!(reused, [0, 130, 128, 127]);
    }
}

#[test]
fn a_prompt_past_the_reuse_capacity_starts_fresh_caches() {
    let t = adapter_tiny(SEED);
    // The second turn needs 23 rows: fresh caches of 23 rows, reused by the third.
    let reused = check(
        &t,
        16,
        base(),
        5,
        &[Next::Extend(4), Next::Shorter(9)],
        false,
    );
    assert_eq!(reused, [0, 0, 8]);
}

fn sampled(seed: u64) -> TokenSelection {
    TokenSelection::Sample(ok(SamplingConfig::new(2.0, None, None, seed)))
}

#[test]
fn a_new_sampling_config_keeps_the_reused_prefix() {
    let t = adapter_tiny(SEED);
    let mut runtime =
        runtime_for(&t, None, ReferenceFaultPlan::new()).with_sequence_reuse(CAPACITY);
    let first = ok(runtime.generate(request(&base(), 4).with_selection(sampled(1))));
    let prompt = next_prompt(Next::Extend(2), &base(), first.tokens(), 0);
    let second = request(&prompt, 4).with_selection(sampled(9));
    let got = ok(runtime.generate(second.clone()));
    let fresh = ok(runtime_for(&t, None, ReferenceFaultPlan::new()).generate(second));
    assert_eq!(got.reused_prompt_tokens(), 13);
    assert_same(1, &got, &fresh);
}

fn turns_with_fault(runtime: &mut Rt) -> Result<GenerationOutcome, RuntimeError> {
    let first = ok(runtime.generate(request(&base(), 5)));
    let prompt = next_prompt(Next::Extend(6), &base(), first.tokens(), 0);
    runtime.generate(request(&prompt, 5))
}

#[test]
fn a_failed_turn_releases_the_kept_caches() {
    let t = adapter_tiny(SEED);
    let faults =
        ReferenceFaultPlan::new().fail_numerical_on_call(NumericalPrimitive::IndexerScore, 16);
    let mut runtime = runtime_for(&t, None, faults).with_sequence_reuse(CAPACITY);
    assert!(turns_with_fault(&mut runtime).is_err());
    assert_eq!(runtime.retained_sequence_tokens(), 0);
    assert_clean(&runtime);
    let again = ok(runtime.generate(request(&base(), 5)));
    let fresh = ok(runtime_for(&t, None, ReferenceFaultPlan::new()).generate(request(&base(), 5)));
    assert_eq!(again.reused_prompt_tokens(), 0);
    assert_same(2, &again, &fresh);
}

#[test]
fn turning_reuse_off_releases_the_kept_caches() {
    let t = adapter_tiny(SEED);
    let mut runtime =
        runtime_for(&t, None, ReferenceFaultPlan::new()).with_sequence_reuse(CAPACITY);
    ok(runtime.generate(request(&base(), 3)));
    assert_eq!(runtime.retained_sequence_tokens(), 12);
    ok(runtime.set_sequence_reuse(None));
    assert_clean(&runtime);
    let again = ok(runtime.generate(request(&base(), 3)));
    assert_eq!(again.reused_prompt_tokens(), 0);
    assert_clean(&runtime);
}

/// Stops after every possible pass over the layers of a 23 token prompt whose
/// chunks of 5 start at no multiple of the group size.
#[test]
fn a_prompt_stopped_between_layers_leaves_a_sequence_like_a_shorter_one() {
    let t = adapter_tiny(SEED);
    let open = || {
        runtime_for(&t, None, ReferenceFaultPlan::new())
            .with_sequence_reuse(CAPACITY)
            .with_prompt_lanes(5)
            .with_grouped_prompt_rows(2)
    };
    let prompt = filler(5, 23);
    let mut counted = StopAfter::default();
    let fresh = ok(open().generate_observed(request(&prompt, 4), &mut counted));
    assert!(counted.passes > 5);
    let mut kept = std::collections::BTreeSet::new();
    for at in 1..=counted.passes {
        let mut runtime = open();
        let mut observer = StopAfter {
            at: Some(at),
            passes: 0,
        };
        let outcome = ok(runtime.generate_observed(request(&prompt, 4), &mut observer));
        assert_eq!(outcome.stop_reason(), GenerationStopReason::Observer);
        assert!(outcome.tokens().is_empty());
        assert_eq!(runtime.activation_store().resident_bytes(), 0);
        kept.insert(runtime.retained_sequence_tokens());
        ok(runtime.poison_retained_caches(u64::MAX));
        let again = ok(runtime.generate(request(&prompt, 4)));
        assert_same(at, &again, &fresh);
        ok(runtime.drop_retained_sequence());
        assert_clean(&runtime);
    }
    assert_eq!(kept.into_iter().collect::<Vec<_>>(), [0, 5, 10, 15, 20, 22]);
}

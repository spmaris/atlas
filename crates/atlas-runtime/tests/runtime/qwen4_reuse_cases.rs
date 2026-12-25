//! Sequence reuse scenarios shared by the CPU and ROCm tests: every turn of a
//! conversation on one runtime equals a fresh run of the same prompt.

use atlas_backend::ModelBackend;
use atlas_core::{ExecutionTraceId, TokenId, TokenPosition};
use atlas_runtime::{GenerationOutcome, GenerationRequest, Runtime, qwen4_streams_bytes_with};
use atlas_testkit::ok;

pub const CAPACITY: u64 = 64;
const VOCABULARY: u64 = 15;

/// How the next prompt relates to the previous turn; the number is how many
/// new tokens follow.
#[derive(Clone, Copy, Debug)]
pub enum Next {
    /// The previous prompt and every generated token: continues the live state.
    Live(usize),
    /// The previous prompt, then a token other than the first generated one: restores the mark.
    Diverge(usize),
    /// A different first token: starts from zero.
    Unrelated(usize),
    /// Like `Live`, after the retained state was dropped explicitly.
    Dropped(usize),
    /// Like `Unrelated`, after the retained rows were filled with NaN.
    Stale(usize),
}

fn filler(seed: u64, count: usize) -> Vec<u64> {
    (0..count as u64)
        .map(|index| (seed * 7 + index * 5 + 3) % VOCABULARY)
        .collect()
}

fn request(prompt: &[u64], new_tokens: u64) -> GenerationRequest {
    GenerationRequest::from_prompt(
        ExecutionTraceId::new(0),
        prompt.iter().map(|id| TokenId::new(*id)).collect(),
        new_tokens,
    )
    .with_logits_digests(true)
}

fn assert_same(turn: usize, got: &GenerationOutcome, fresh: &GenerationOutcome) {
    assert_eq!(got.tokens(), fresh.tokens(), "turn {turn}: tokens");
    assert_eq!(got.steps().len(), fresh.steps().len(), "turn {turn}: steps");
    for (index, (a, b)) in got.steps().iter().zip(fresh.steps()).enumerate() {
        assert_eq!(
            a.logits_digest(),
            b.logits_digest(),
            "turn {turn}: step {index} logits"
        );
    }
}

/// Runs a first prompt of `first` tokens, then one turn per entry of `turns`,
/// all on one runtime with reuse; each turn must equal a fresh runtime with
/// and without reuse, the latter token by token. Returns the reused prompt tokens per turn.
pub fn check<B: ModelBackend>(
    make: &dyn Fn() -> Runtime<B>,
    first: usize,
    new_tokens: u64,
    turns: &[Next],
) -> Vec<u64> {
    let mut runtime = make().with_sequence_reuse(CAPACITY);
    let mut prompt = filler(1, first);
    let mut reused = Vec::new();
    for turn in 0..=turns.len() {
        let got = ok(runtime.generate(request(&prompt, new_tokens)));
        let fresh = ok(make()
            .with_sequence_reuse(CAPACITY)
            .generate(request(&prompt, new_tokens)));
        assert_same(turn, &got, &fresh);
        assert_eq!(fresh.reused_prompt_tokens(), 0);
        let plain = ok(make()
            .with_prompt_chunk(1)
            .generate(request(&prompt, new_tokens)));
        assert_same(turn, &got, &plain);
        reused.push(got.reused_prompt_tokens());
        let Some(next) = turns.get(turn) else {
            break;
        };
        let generated: Vec<u64> = got.tokens().iter().map(|token| token.value()).collect();
        let seed = turn as u64 + 2;
        prompt = match *next {
            Next::Live(extra) | Next::Dropped(extra) => {
                if matches!(next, Next::Dropped(_)) {
                    ok(runtime.drop_retained_sequence());
                    assert_eq!(runtime.retained_sequence_tokens(), 0);
                }
                [prompt, generated, filler(seed, extra)].concat()
            }
            Next::Diverge(extra) => {
                let other = (generated[0] + 1) % VOCABULARY;
                [prompt, vec![other], filler(seed, extra)].concat()
            }
            Next::Unrelated(extra) | Next::Stale(extra) => {
                if matches!(next, Next::Stale(_)) {
                    ok(runtime.poison_retained_rows());
                }
                let other = (prompt[0] + 1) % VOCABULARY;
                [vec![other], filler(seed, extra)].concat()
            }
        };
    }
    reused
}

/// A prompt of `length` tokens walked in chunks of each size in `chunks`
/// equals the same prompt token by token, bit for bit.
pub fn check_chunks<B: ModelBackend>(
    make: &dyn Fn() -> Runtime<B>,
    length: usize,
    new_tokens: u64,
    chunks: &[u64],
) {
    let prompt = filler(1, length);
    let single = ok(make()
        .with_prompt_chunk(1)
        .generate(request(&prompt, new_tokens)));
    for &chunk in chunks {
        let got = ok(make()
            .with_prompt_chunk(chunk)
            .generate(request(&prompt, new_tokens)));
        assert_same(chunk as usize, &got, &single);
    }
}

/// Scratch bytes one prompt row leaves in a fresh state, those a chunk of
/// the runtime's prompt chunk leaves, and what the reservation allows on top of
/// the first; panics unless the chunk stays within it.
pub fn check_chunk_scratch<B: ModelBackend>(
    runtime: &mut Runtime<B>,
    ids: &[u64],
    capacity: u64,
) -> (u64, u64, u64) {
    let tokens: Vec<TokenId> = ids.iter().map(|id| TokenId::new(*id)).collect();
    let chunk = runtime.prompt_chunk();
    let rows = usize::try_from(chunk).unwrap_or(usize::MAX);
    let mut scratch = [0_u64; 2];
    let mut fresh = 0;
    for (slot, count) in [1, rows].into_iter().enumerate() {
        let mut state = ok(runtime.new_qwen4_state(capacity));
        fresh = state.state_bytes();
        ok(runtime.run_qwen4_prompt_chunk(&tokens[..count], TokenPosition::new(0), &mut state));
        scratch[slot] = state.state_bytes() - fresh;
        ok(runtime.release_qwen4_state(state));
    }
    let reserved = ok(qwen4_streams_bytes_with(runtime.plan(), 1, capacity, chunk));
    let allowed = reserved - fresh;
    println!(
        "scratch: one row {} B, chunk {} B, reserved extra {allowed} B",
        scratch[0], scratch[1]
    );
    assert!(
        scratch[1] - scratch[0] <= allowed,
        "chunk scratch {} over one row's {} exceeds the reserved {allowed}",
        scratch[1],
        scratch[0]
    );
    (scratch[0], scratch[1], allowed)
}

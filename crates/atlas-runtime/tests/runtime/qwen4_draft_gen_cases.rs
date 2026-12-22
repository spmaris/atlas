//! Drafting generation scenarios shared by the CPU and ROCm tests: every
//! step equals plain greedy generation, whatever the drafts and however the
//! generation stops, across turns that reuse the held state.

use std::cell::RefCell;

use atlas_backend::ModelBackend;
use atlas_core::{ExecutionTraceId, TokenId, TokenPosition};
use atlas_runtime::{
    DraftHook, DraftPolicy, DraftStats, GenerationControl, GenerationObserver, GenerationOutcome,
    GenerationRequest, GenerationStep, Runtime,
};
use atlas_testkit::ok;

const VOCABULARY: u64 = 16;
const REUSE_ROWS: u64 = 64;

thread_local! {
    /// Plain generation's picks by position, read by the hooks.
    static PICKS: RefCell<Vec<(u64, u64)>> = const { RefCell::new(Vec::new()) };
}

fn expected(at: u64) -> Option<u64> {
    PICKS.with(|picks| {
        picks
            .borrow()
            .iter()
            .find(|(position, _)| *position == at)
            .map(|(_, token)| *token)
    })
}

/// Drafts the token the trunk will pick: every draft is accepted.
pub fn right(at: u64, _head: Option<TokenId>) -> Option<TokenId> {
    expected(at).map(TokenId::new)
}

/// Drafts a token the trunk will not pick: every draft is undone.
pub fn wrong(at: u64, _head: Option<TokenId>) -> Option<TokenId> {
    expected(at).map(|token| TokenId::new((token + 1) % VOCABULARY))
}

/// Wrong at every third position, right elsewhere.
pub fn mixed(at: u64, head: Option<TokenId>) -> Option<TokenId> {
    if at.is_multiple_of(3) {
        wrong(at, head)
    } else {
        right(at, head)
    }
}

/// `mixed` shifted by one position.
pub fn mixed_one(at: u64, head: Option<TokenId>) -> Option<TokenId> {
    mixed(at + 2, head)
}

/// `mixed` shifted by two positions.
pub fn mixed_two(at: u64, head: Option<TokenId>) -> Option<TokenId> {
    mixed(at + 1, head)
}

/// Drafting by `policy` with the head's thresholds at zero and `depth` rows.
pub const fn deep(depth: u32) -> DraftPolicy {
    DraftPolicy {
        tau: 0.0,
        p_min: 0.0,
        depth,
    }
}

pub fn filler(seed: u64, count: usize) -> Vec<u64> {
    (0..count as u64)
        .map(|index| (seed * 7 + index * 5 + 3) % VOCABULARY)
        .collect()
}

/// How one turn is generated.
#[derive(Clone, Copy)]
pub struct Turn<'a> {
    pub prompt: &'a [u64],
    pub new_tokens: u64,
    pub stop_token: Option<u64>,
    pub stop_after: Option<usize>,
}

impl<'a> Turn<'a> {
    pub fn new(prompt: &'a [u64], new_tokens: u64) -> Self {
        Self {
            prompt,
            new_tokens,
            stop_token: None,
            stop_after: None,
        }
    }
}

/// Stops the generation at its `n`th step.
struct StopAfter(Option<usize>);

impl GenerationObserver for StopAfter {
    fn generated(&mut self, _step: &GenerationStep) -> GenerationControl {
        let Some(left) = self.0.as_mut() else {
            return GenerationControl::Continue;
        };
        *left = left.saturating_sub(1);
        match *left {
            0 => GenerationControl::Stop,
            _ => GenerationControl::Continue,
        }
    }
}

/// Plain greedy picks of `prompt`.
pub fn plain_picks<B: ModelBackend>(
    runtime: &mut Runtime<B>,
    prompt: &[u64],
    new_tokens: u64,
) -> Vec<u64> {
    generate(runtime, Turn::new(prompt, new_tokens), None)
        .tokens()
        .iter()
        .map(|t| t.value())
        .collect()
}

fn request(turn: Turn<'_>, policy: Option<DraftPolicy>, adaptive: bool) -> GenerationRequest {
    let mut request = GenerationRequest::from_prompt(
        ExecutionTraceId::new(0),
        turn.prompt.iter().map(|id| TokenId::new(*id)).collect(),
        turn.new_tokens,
    )
    .with_logits_digests(true);
    if let Some(token) = turn.stop_token {
        request = request.with_stop_token(TokenId::new(token));
    }
    match policy {
        Some(policy) => request
            .with_draft_policy(policy)
            .with_draft_adaptive(adaptive),
        None => request,
    }
}

fn generate<B: ModelBackend>(
    runtime: &mut Runtime<B>,
    turn: Turn<'_>,
    policy: Option<DraftPolicy>,
) -> GenerationOutcome {
    generate_with(runtime, turn, policy, false)
}

fn generate_with<B: ModelBackend>(
    runtime: &mut Runtime<B>,
    turn: Turn<'_>,
    policy: Option<DraftPolicy>,
    adaptive: bool,
) -> GenerationOutcome {
    ok(runtime.generate_observed(
        request(turn, policy, adaptive),
        &mut StopAfter(turn.stop_after),
    ))
}

/// Every step field but the timings, and how the generation ended.
fn assert_same(label: &str, got: &GenerationOutcome, plain: &GenerationOutcome) {
    assert_eq!(got.tokens(), plain.tokens(), "{label}: tokens");
    assert_eq!(got.stop_reason(), plain.stop_reason(), "{label}: stop");
    assert_eq!(
        got.reused_prompt_tokens(),
        plain.reused_prompt_tokens(),
        "{label}: reused"
    );
    assert_eq!(got.steps().len(), plain.steps().len(), "{label}: steps");
    for (index, (a, b)) in got.steps().iter().zip(plain.steps()).enumerate() {
        let fields = |s: &GenerationStep| {
            (
                s.input_token(),
                s.position(),
                s.selected_token(),
                s.selected_logit().to_bits(),
                s.logits_digest(),
                s.kv_committed_rows(),
                s.kv_capacity_rows(),
            )
        };
        assert_eq!(fields(a), fields(b), "{label}: step {index}");
    }
}

/// Generates `turns` plainly and by adaptive drafting up to `depth` rows, the
/// drafting twice on fresh runtimes: every step of both must equal plain
/// generation (tokens, selected logits and logits digests), and the two
/// drafting runs must walk and draft alike turn by turn. Returns the stats of
/// the first run's turns. With `hook` the drafted tokens are the hook's, so
/// drafts are made and refused whatever the head's confidence.
pub fn check_adaptive<B: ModelBackend>(
    make: &dyn Fn() -> Runtime<B>,
    turns: &[Turn<'_>],
    depth: u32,
    hook: Option<DraftHook>,
) -> Vec<DraftStats> {
    let policy = deep(depth);
    let mut plain = make();
    let mut wants = Vec::new();
    let mut picks = Vec::new();
    for turn in turns {
        let want = generate(&mut plain, *turn, None);
        picks.push(
            want.steps()
                .iter()
                .map(|s| (s.position().value(), s.selected_token().value()))
                .collect::<Vec<_>>(),
        );
        wants.push(want);
    }
    let mut runs = Vec::new();
    for _ in 0..2 {
        let mut drafting = make();
        ok(drafting.enable_qwen4_draft());
        drafting.set_qwen4_draft_hook(hook);
        let mut stats = Vec::new();
        for (index, (turn, want)) in turns.iter().zip(&wants).enumerate() {
            PICKS.with(|cell| cell.borrow_mut().clone_from(&picks[index]));
            let got = generate_with(&mut drafting, *turn, Some(policy), true);
            assert_same(&format!("adaptive turn {index}"), &got, want);
            let mut seen = ok(drafting.qwen4_draft_stats().ok_or("no draft stats"));
            seen.head_nanoseconds = 0;
            stats.push(seen);
        }
        runs.push(stats);
    }
    assert_eq!(
        runs[0], runs[1],
        "adaptive drafting decides alike on a repeat"
    );
    runs.swap_remove(0)
}

/// `check_at` drafting one row per walk at `tau`.
pub fn check<B: ModelBackend>(
    make: &dyn Fn() -> Runtime<B>,
    turns: &[Turn<'_>],
    reuse: bool,
    tau: f32,
    hook: Option<DraftHook>,
) -> Vec<DraftStats> {
    check_at(make, turns, reuse, DraftPolicy::new(tau), hook)
}

/// Generates `turns` in order on a plain runtime and on a drafting one with
/// `hook` (or the head by `policy`), both reusing their held state when
/// `reuse`; every turn must match. Returns the drafting stats of each turn.
pub fn check_at<B: ModelBackend>(
    make: &dyn Fn() -> Runtime<B>,
    turns: &[Turn<'_>],
    reuse: bool,
    policy: DraftPolicy,
    hook: Option<DraftHook>,
) -> Vec<DraftStats> {
    let with_reuse = |runtime: Runtime<B>| match reuse {
        true => runtime.with_sequence_reuse(REUSE_ROWS),
        false => runtime,
    };
    let mut plain = with_reuse(make());
    let mut drafting = with_reuse(make());
    ok(drafting.enable_qwen4_draft());
    drafting.set_qwen4_draft_hook(hook);
    let mut stats = Vec::new();
    for (index, turn) in turns.iter().enumerate() {
        let want = generate(&mut plain, *turn, None);
        let first = turn.prompt.len() as u64 - 1;
        PICKS.with(|picks| {
            *picks.borrow_mut() = want
                .steps()
                .iter()
                .map(|s| (s.position().value(), s.selected_token().value()))
                .collect();
        });
        assert_eq!(
            want.steps().first().map(|s| s.position().value()),
            Some(first)
        );
        let got = generate(&mut drafting, *turn, Some(policy));
        assert_same(&format!("turn {index}"), &got, &want);
        stats.push(ok(drafting.qwen4_draft_stats().ok_or("no draft stats")));
    }
    stats
}

/// Generates `turns` plainly and by drafting with the head limited to
/// `subset`; every turn must match. Returns the drafting stats of each turn.
pub fn check_limited<B: ModelBackend>(
    make: &dyn Fn() -> Runtime<B>,
    turns: &[Turn<'_>],
    subset: &[u64],
    policy: DraftPolicy,
) -> Vec<DraftStats> {
    let list: Vec<TokenId> = subset.iter().map(|id| TokenId::new(*id)).collect();
    let mut plain = make();
    let mut drafting = make();
    ok(drafting.enable_qwen4_draft());
    ok(drafting.limit_qwen4_draft_vocabulary(&list));
    let mut stats = Vec::new();
    for (index, turn) in turns.iter().enumerate() {
        let want = generate(&mut plain, *turn, None);
        let got = generate(&mut drafting, *turn, Some(policy));
        assert_same(&format!("subset {subset:?}, turn {index}"), &got, &want);
        stats.push(ok(drafting.qwen4_draft_stats().ok_or("no draft stats")));
    }
    stats
}

/// `conversation_at` drafting one row per walk.
pub fn conversation<B: ModelBackend>(
    make: &dyn Fn() -> Runtime<B>,
    hook: DraftHook,
    stop: (Option<u64>, Option<usize>),
) -> Vec<DraftStats> {
    conversation_at(make, hook, stop, deep(1))
}

/// A conversation: the first prompt, its continuation with every generated
/// token, then a divergent turn restoring the mark.
pub fn conversation_at<B: ModelBackend>(
    make: &dyn Fn() -> Runtime<B>,
    hook: DraftHook,
    stop: (Option<u64>, Option<usize>),
    policy: DraftPolicy,
) -> Vec<DraftStats> {
    let first = filler(1, 9);
    let mut plain = make().with_sequence_reuse(REUSE_ROWS);
    let opening = Turn {
        stop_token: stop.0,
        stop_after: stop.1,
        ..Turn::new(&first, 7)
    };
    let generated: Vec<u64> = generate(&mut plain, opening, None)
        .tokens()
        .iter()
        .map(|t| t.value())
        .collect();
    let live = [first.clone(), generated.clone(), filler(2, 3)].concat();
    let other = (generated[0] + 1) % VOCABULARY;
    let diverge = [first.clone(), vec![other], filler(3, 2)].concat();
    let turns = [
        opening,
        Turn::new(&live, 6),
        Turn::new(&diverge, 5),
        Turn::new(&live, 6),
    ];
    check_at(make, &turns, true, policy, Some(hook))
}

fn ids(seed: u64, count: usize) -> Vec<TokenId> {
    filler(seed, count).into_iter().map(TokenId::new).collect()
}

fn bits(rows: &[Vec<f32>]) -> Vec<Vec<u32>> {
    rows.iter()
        .map(|row| row.iter().map(|v| v.to_bits()).collect())
        .collect()
}

/// Token-by-token logits of `tokens` at the state's next positions.
fn one_by_one<B: ModelBackend>(
    rt: &mut Runtime<B>,
    state: &mut atlas_runtime::Qwen4State<B::Allocation>,
    tokens: &[TokenId],
) -> Vec<Vec<f32>> {
    tokens
        .iter()
        .map(|token| {
            let at = TokenPosition::new(state.position());
            ok(rt.run_qwen4_token(*token, at, state))
        })
        .collect()
}

/// A split walk of `rows` rows, kept whole or undone to its first `kept` rows, leaves the
/// state those rows leave alone: the walk's kept logits and a later split walk
/// on the same slots equal token-by-token generation, bit for bit.
pub fn check_split_undo<B: ModelBackend>(make: &dyn Fn() -> Runtime<B>, rows: usize) {
    let (prompt, walk, after) = (ids(2, 5), ids(3, rows), ids(4, rows));
    for kept in 1..=rows {
        let mut plain = make();
        let mut state = ok(plain.new_qwen4_state(32));
        let _ = one_by_one(&mut plain, &mut state, &prompt);
        let want_walk = one_by_one(&mut plain, &mut state, &walk[..kept]);
        let want_after = one_by_one(&mut plain, &mut state, &after);
        ok(plain.release_qwen4_state(state));

        let mut rt = make();
        let mut state = ok(rt.new_qwen4_state(32));
        let _ = one_by_one(&mut rt, &mut state, &prompt);
        let mut split = ok(rt.new_qwen4_split(&mut state, rows - 1));
        let walked = ok(rt.run_qwen4_split_rows(&walk, &mut state, &mut split));
        if kept < rows {
            ok(rt.undo_qwen4_split_rows(&mut state, &mut split, kept, rows - kept));
        }
        assert_eq!(state.position(), (prompt.len() + kept) as u64);
        let later = ok(rt.run_qwen4_split_rows(&after, &mut state, &mut split));
        ok(rt.release_qwen4_split(split));
        ok(rt.release_qwen4_state(state));
        assert_eq!(
            bits(&walked[..kept]),
            bits(&want_walk),
            "x{rows} kept {kept}"
        );
        assert_eq!(bits(&later), bits(&want_after), "x{rows} kept {kept}");
    }
}

use atlas_core::{ExecutionTraceId, TokenId, TokenPosition};

use crate::{TokenSelection, TokenSummary};

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GenerationRequest {
    trace: ExecutionTraceId,
    prompt: Vec<TokenId>,
    start_position: TokenPosition,
    max_generated_tokens: u64,
    stop_token: Option<TokenId>,
    selection: TokenSelection,
    /// The draft policy's `tau` and `p_min` bits and its depth.
    draft: Option<(u32, u32, u32)>,
    /// Whether the number of drafted rows is chosen per walk (`tau` and
    /// `p_min` then do not apply and `depth` is the most rows).
    draft_adaptive: bool,
    logits_digests: bool,
}

impl GenerationRequest {
    #[must_use]
    pub fn new(
        trace: ExecutionTraceId,
        initial_token: TokenId,
        start_position: TokenPosition,
        max_generated_tokens: u64,
    ) -> Self {
        Self {
            trace,
            prompt: vec![initial_token],
            start_position,
            max_generated_tokens,
            stop_token: None,
            selection: TokenSelection::Greedy,
            draft: None,
            draft_adaptive: false,
            logits_digests: false,
        }
    }

    #[must_use]
    pub const fn from_prompt(
        trace: ExecutionTraceId,
        prompt: Vec<TokenId>,
        max_generated_tokens: u64,
    ) -> Self {
        Self {
            trace,
            prompt,
            start_position: TokenPosition::new(0),
            max_generated_tokens,
            stop_token: None,
            selection: TokenSelection::Greedy,
            draft: None,
            draft_adaptive: false,
            logits_digests: false,
        }
    }

    #[must_use]
    pub const fn with_stop_token(mut self, token: TokenId) -> Self {
        self.stop_token = Some(token);
        self
    }

    /// Asks every step to carry the FNV digest of its full logits row, which
    /// costs one digest of the full vocabulary per step.
    #[must_use]
    pub const fn with_logits_digests(mut self, on: bool) -> Self {
        self.logits_digests = on;
        self
    }

    /// Whether the steps carry logits digests; off unless asked for.
    #[must_use]
    pub const fn logits_digests(&self) -> bool {
        self.logits_digests
    }

    #[must_use]
    pub const fn with_selection(mut self, selection: TokenSelection) -> Self {
        self.selection = selection;
        self
    }

    /// Asks a greedy Qwen4 generation on a runtime with the draft head to
    /// draft a second row whenever the head's top token has at least
    /// probability `tau`. The steps stay those of plain greedy generation.
    #[must_use]
    pub const fn with_draft(self, tau: f32) -> Self {
        self.with_draft_policy(DraftPolicy::new(tau))
    }

    /// `with_draft` with up to `policy.depth` drafted rows per walk, each
    /// drafted from the head's own streams for the row before it; the depth
    /// is clamped to `1..=MAX_DRAFT_DEPTH`.
    #[must_use]
    pub const fn with_draft_policy(mut self, policy: DraftPolicy) -> Self {
        let depth = match policy.depth {
            0 => 1,
            depth if depth > MAX_DRAFT_DEPTH => MAX_DRAFT_DEPTH,
            depth => depth,
        };
        self.draft = Some((policy.tau.to_bits(), policy.p_min.to_bits(), depth));
        self
    }

    /// Has a drafting generation choose, walk by walk, how many rows to
    /// draft up to its policy's depth, from the head's confidence and what
    /// earlier walks of the generation showed, in place of the policy's
    /// `tau` and `p_min`. The steps stay those of plain greedy generation.
    #[must_use]
    pub const fn with_draft_adaptive(mut self, adaptive: bool) -> Self {
        self.draft_adaptive = adaptive;
        self
    }

    #[must_use]
    pub const fn draft_adaptive(&self) -> bool {
        self.draft_adaptive
    }

    #[must_use]
    pub const fn draft_tau(&self) -> Option<f32> {
        match self.draft {
            Some((tau, _, _)) => Some(f32::from_bits(tau)),
            None => None,
        }
    }

    #[must_use]
    pub const fn draft_policy(&self) -> Option<DraftPolicy> {
        match self.draft {
            Some((tau, p_min, depth)) => Some(DraftPolicy {
                tau: f32::from_bits(tau),
                p_min: f32::from_bits(p_min),
                depth,
            }),
            None => None,
        }
    }

    #[must_use]
    pub const fn selection(&self) -> TokenSelection {
        self.selection
    }

    #[must_use]
    pub const fn trace(&self) -> ExecutionTraceId {
        self.trace
    }

    #[must_use]
    pub fn initial_token(&self) -> Option<TokenId> {
        self.prompt.first().copied()
    }

    #[must_use]
    pub fn prompt(&self) -> &[TokenId] {
        &self.prompt
    }

    #[must_use]
    pub const fn start_position(&self) -> TokenPosition {
        self.start_position
    }

    #[must_use]
    pub const fn max_generated_tokens(&self) -> u64 {
        self.max_generated_tokens
    }

    #[must_use]
    pub const fn stop_token(&self) -> Option<TokenId> {
        self.stop_token
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GenerationControl {
    Continue,
    Stop,
}

pub trait GenerationObserver {
    fn generated(&mut self, step: &GenerationStep) -> GenerationControl;

    fn prompt_token(&mut self, _position: u64) -> GenerationControl {
        GenerationControl::Continue
    }

    /// Asked only by prompts walked in lanes, so never by a Qwen4 prompt:
    /// after each pass of such a walk over the layers. The first pass ends
    /// when every position of the walk has chosen the experts of the first
    /// routed layer and none has run; each later pass runs the chosen experts
    /// and goes on to the next routed layer's choice, the last one to the end
    /// of the walk, and is asked about too. A walk is one chunk of the prompt,
    /// or a leading part of one that the activation store cannot hold whole. A
    /// stop ends the run as [`GenerationStopReason::Observer`] without a
    /// token. It drops the walk, so the sequence ends before the walk's first
    /// position, unless the pass just made finished every position, which the
    /// sequence then keeps.
    fn prompt_layer(&mut self) -> GenerationControl {
        GenerationControl::Continue
    }
}

/// Test hook choosing a drafting step's second row: given the step's
/// position and the head's top token, the token to draft, if any.
pub type DraftHook = fn(u64, Option<TokenId>) -> Option<TokenId>;

/// The most drafted rows one walk carries.
pub const MAX_DRAFT_DEPTH: u32 = 3;
const DEPTH: usize = MAX_DRAFT_DEPTH as usize;

/// How a drafting generation drafts: the first drafted row of a walk needs
/// the head's top probability to reach `tau`, every further one `p_min`, and
/// a walk carries at most `depth` drafted rows.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DraftPolicy {
    pub tau: f32,
    pub p_min: f32,
    pub depth: u32,
}

impl DraftPolicy {
    /// One drafted row per walk at threshold `tau`.
    #[must_use]
    pub const fn new(tau: f32) -> Self {
        Self {
            tau,
            p_min: 0.0,
            depth: 1,
        }
    }
}

/// What drafting did over one generation.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct DraftStats {
    /// Drafted rows walked.
    pub drafted: u64,
    /// Drafted rows whose token was the trunk's pick and that were emitted.
    pub accepted: u64,
    /// Drafted rows undone: rejected, or the generation stopped before them.
    pub rollbacks: u64,
    /// Trunk walks of the decode loop.
    pub trunk_walks: u64,
    /// Draft head calls and their wall time, prompt rows included.
    pub head_calls: u64,
    pub head_nanoseconds: u128,
    /// Trunk walks by how many drafted rows they carried, from none.
    pub walks_by_drafts: [u64; DEPTH + 1],
    /// Drafted and accepted rows by their place in the walk, from the first.
    pub drafted_by_depth: [u64; DEPTH],
    pub accepted_by_depth: [u64; DEPTH],
    /// Trunk walks by how many steps they emitted, from none.
    pub walks_by_emitted: [u64; DEPTH + 2],
}

impl DraftStats {
    /// Adds `other`'s counts to these.
    pub fn add(&mut self, other: &Self) {
        self.drafted += other.drafted;
        self.accepted += other.accepted;
        self.rollbacks += other.rollbacks;
        self.trunk_walks += other.trunk_walks;
        self.head_calls += other.head_calls;
        self.head_nanoseconds += other.head_nanoseconds;
        let pairs = [
            (&mut self.walks_by_drafts[..], &other.walks_by_drafts[..]),
            (&mut self.drafted_by_depth[..], &other.drafted_by_depth[..]),
            (
                &mut self.accepted_by_depth[..],
                &other.accepted_by_depth[..],
            ),
            (&mut self.walks_by_emitted[..], &other.walks_by_emitted[..]),
        ];
        for (sum, add) in pairs {
            for (sum, add) in sum.iter_mut().zip(add) {
                *sum += add;
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GenerationStopReason {
    TokenLimit,
    StopToken,
    Observer,
}

#[derive(Clone, Debug, PartialEq)]
pub struct GenerationStep {
    pub(crate) input_token: TokenId,
    pub(crate) position: TokenPosition,
    pub(crate) selected_token: TokenId,
    pub(crate) selected_logit: f32,
    pub(crate) logits_digest: Option<u64>,
    pub(crate) summary: TokenSummary,
    pub(crate) latency_nanoseconds: u128,
    pub(crate) kv_committed_rows: u64,
    pub(crate) kv_capacity_rows: u64,
}

impl GenerationStep {
    #[must_use]
    pub const fn input_token(&self) -> TokenId {
        self.input_token
    }

    #[must_use]
    pub const fn position(&self) -> TokenPosition {
        self.position
    }

    #[must_use]
    pub const fn selected_token(&self) -> TokenId {
        self.selected_token
    }

    #[must_use]
    pub const fn selected_logit(&self) -> f32 {
        self.selected_logit
    }

    /// The digest of the step's logits; `None` unless the request asked for
    /// digests.
    #[must_use]
    pub const fn logits_digest(&self) -> Option<u64> {
        self.logits_digest
    }

    #[must_use]
    pub const fn summary(&self) -> &TokenSummary {
        &self.summary
    }

    #[must_use]
    pub const fn latency_nanoseconds(&self) -> u128 {
        self.latency_nanoseconds
    }

    #[must_use]
    pub const fn kv_committed_rows(&self) -> u64 {
        self.kv_committed_rows
    }

    #[must_use]
    pub const fn kv_capacity_rows(&self) -> u64 {
        self.kv_capacity_rows
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct GenerationOutcome {
    pub(crate) tokens: Vec<TokenId>,
    pub(crate) steps: Vec<GenerationStep>,
    pub(crate) stop_reason: GenerationStopReason,
    pub(crate) prompt_tokens: u64,
    pub(crate) reused_prompt_tokens: u64,
    pub(crate) prompt_nanoseconds: u64,
    pub(crate) checkpoint_bytes: u64,
    pub(crate) h2d_bytes: u64,
    pub(crate) kv_cache_bytes: u64,
    pub(crate) total_nanoseconds: u128,
}

impl GenerationOutcome {
    #[must_use]
    pub fn tokens(&self) -> &[TokenId] {
        &self.tokens
    }

    #[must_use]
    pub fn steps(&self) -> &[GenerationStep] {
        &self.steps
    }

    #[must_use]
    pub const fn stop_reason(&self) -> GenerationStopReason {
        self.stop_reason
    }

    #[must_use]
    pub const fn prompt_tokens(&self) -> u64 {
        self.prompt_tokens
    }

    /// Leading prompt tokens taken from a retained sequence instead of forwarded.
    #[must_use]
    pub const fn reused_prompt_tokens(&self) -> u64 {
        self.reused_prompt_tokens
    }

    /// Wall-clock nanoseconds of the prefill forwards, that is every prompt
    /// token but the last, which stop after the last attention operation and
    /// produce no logits. The last prompt
    /// token's forward is the first step's `latency_nanoseconds`.
    #[must_use]
    pub const fn prompt_nanoseconds(&self) -> u64 {
        self.prompt_nanoseconds
    }

    #[must_use]
    pub const fn checkpoint_bytes(&self) -> u64 {
        self.checkpoint_bytes
    }

    #[must_use]
    pub const fn h2d_bytes(&self) -> u64 {
        self.h2d_bytes
    }

    #[must_use]
    pub const fn kv_cache_bytes(&self) -> u64 {
        self.kv_cache_bytes
    }

    #[must_use]
    pub const fn total_nanoseconds(&self) -> u128 {
        self.total_nanoseconds
    }
}

/// FNV-1a 64-bit digest over the little-endian bits of every logit, so two
/// logits rows compare bit for bit without keeping the rows.
#[must_use]
pub fn logits_digest(logits: &[f32]) -> u64 {
    let mut digest = 0xcbf2_9ce4_8422_2325_u64;
    for value in logits {
        for byte in value.to_bits().to_le_bytes() {
            digest ^= u64::from(byte);
            digest = digest.wrapping_mul(0x0100_0000_01b3);
        }
    }
    digest
}

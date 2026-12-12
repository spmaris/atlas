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
    draft_tau: Option<u32>,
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
            draft_tau: None,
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
            draft_tau: None,
        }
    }

    #[must_use]
    pub const fn with_stop_token(mut self, token: TokenId) -> Self {
        self.stop_token = Some(token);
        self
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
    pub const fn with_draft(mut self, tau: f32) -> Self {
        self.draft_tau = Some(tau.to_bits());
        self
    }

    #[must_use]
    pub const fn draft_tau(&self) -> Option<f32> {
        match self.draft_tau {
            Some(bits) => Some(f32::from_bits(bits)),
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
}

/// Test hook choosing a drafting step's second row: given the step's
/// position and the head's top token, the token to draft, if any.
pub type DraftHook = fn(u64, Option<TokenId>) -> Option<TokenId>;

/// What drafting did over one generation.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct DraftStats {
    /// Steps that walked a drafted second row.
    pub drafted: u64,
    /// Drafted rows whose token was the trunk's pick.
    pub accepted: u64,
    /// Drafted rows undone: rejected, or the generation stopped before them.
    pub rollbacks: u64,
    /// Trunk walks of the decode loop.
    pub trunk_walks: u64,
    /// Draft head calls and their wall time, prompt rows included.
    pub head_calls: u64,
    pub head_nanoseconds: u128,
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
    pub(crate) logits_digest: u64,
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

    #[must_use]
    pub const fn logits_digest(&self) -> u64 {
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

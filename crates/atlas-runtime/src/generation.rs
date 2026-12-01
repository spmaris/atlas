use atlas_core::{ExecutionTraceId, TokenId, TokenPosition};

use crate::TokenSummary;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GenerationRequest {
    trace: ExecutionTraceId,
    initial_token: TokenId,
    start_position: TokenPosition,
    max_generated_tokens: u64,
}

impl GenerationRequest {
    #[must_use]
    pub const fn new(
        trace: ExecutionTraceId,
        initial_token: TokenId,
        start_position: TokenPosition,
        max_generated_tokens: u64,
    ) -> Self {
        Self {
            trace,
            initial_token,
            start_position,
            max_generated_tokens,
        }
    }

    #[must_use]
    pub const fn trace(&self) -> ExecutionTraceId {
        self.trace
    }

    #[must_use]
    pub const fn initial_token(&self) -> TokenId {
        self.initial_token
    }

    #[must_use]
    pub const fn start_position(&self) -> TokenPosition {
        self.start_position
    }

    #[must_use]
    pub const fn max_generated_tokens(&self) -> u64 {
        self.max_generated_tokens
    }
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

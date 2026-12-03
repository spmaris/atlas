use std::{num::NonZeroUsize, path::PathBuf};

use atlas_runtime::{SamplingConfig, StageSynchronization, TokenSelection};
use clap::{Args, ValueEnum};

use crate::error::CliError;

/// The backend a chat runs on. `all` is a diagnostics notion of `devices` and
/// has no meaning for a model run.
#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
pub enum ChatBackend {
    Cpu,
    Rocm,
}

/// Which numerics the plan runs under.
#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
pub enum ChatNumerics {
    /// Plain F32 arithmetic.
    F32,
    /// The upstream quantization-aware numerics (FP8 activations, BF16 outputs).
    Qat,
}

#[derive(Args, Debug)]
pub struct ChatArgs {
    /// DeepSeek-V4-Flash checkpoint directory (config.json, tokenizer.json and
    /// model.safetensors.index.json).
    #[arg(long)]
    pub checkpoint: PathBuf,
    #[arg(long, value_enum)]
    pub backend: ChatBackend,
    /// Device ordinal within the chosen backend.
    #[arg(long, default_value_t = 0)]
    pub select: u32,
    /// Most tokens one answer may generate.
    #[arg(long, default_value_t = 128, value_parser = clap::value_parser!(u64).range(1..))]
    pub max_new_tokens: u64,
    #[arg(long)]
    pub system: Option<String>,
    /// Answer this one prompt and exit. Without it, lines are read from stdin
    /// until end of input and the conversation is kept.
    #[arg(long)]
    pub prompt: Option<String>,
    #[arg(long, value_enum, default_value_t = ChatNumerics::F32)]
    pub numerics: ChatNumerics,
    /// Sample the next token with this temperature (default 1.0 once any
    /// sampling flag is given). Without a sampling flag the chat is greedy.
    #[arg(long)]
    pub temperature: Option<f32>,
    /// Sample only among the K most likely tokens.
    #[arg(long)]
    pub top_k: Option<NonZeroUsize>,
    /// Sample only among the smallest set of tokens whose probability reaches
    /// P, in (0, 1].
    #[arg(long)]
    pub top_p: Option<f32>,
    /// Seed of the sampler (default 0, so a sampled chat is reproducible).
    /// Needs --temperature, --top-k or --top-p.
    #[arg(long)]
    pub seed: Option<u64>,
    #[arg(long, hide = true, conflicts_with = "deferred_sync_experts_only")]
    pub deferred_sync: bool,
    #[arg(long, hide = true)]
    pub deferred_sync_experts_only: bool,
}

impl ChatArgs {
    pub const fn stage_synchronization(&self) -> StageSynchronization {
        if self.deferred_sync || self.deferred_sync_experts_only {
            StageSynchronization::Deferred {
                experts: true,
                rest: self.deferred_sync,
            }
        } else {
            StageSynchronization::PerStage
        }
    }

    /// Greedy unless `--temperature`, `--top-k` or `--top-p` is given.
    pub fn selection(&self) -> Result<TokenSelection, CliError> {
        if self.temperature.is_none() && self.top_k.is_none() && self.top_p.is_none() {
            if self.seed.is_some() {
                return Err(CliError::SeedWithoutSampling);
            }
            return Ok(TokenSelection::Greedy);
        }
        match SamplingConfig::new(
            self.temperature.unwrap_or(1.0),
            self.top_k,
            self.top_p,
            self.seed.unwrap_or(0),
        ) {
            Ok(config) => Ok(TokenSelection::Sample(config)),
            Err(source) => Err(CliError::Sampling(source)),
        }
    }
}

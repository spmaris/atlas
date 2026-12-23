use std::{num::NonZeroUsize, path::PathBuf};

use atlas_core::{LinearArithmetic, Summation};
use atlas_runtime::{DraftPolicy, SamplingConfig, TokenSelection};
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
    /// Checkpoint directory (config.json, the tokenizer and
    /// model.safetensors.index.json). The model family is read from the
    /// `model_type` of config.json: DeepSeek-V4-Flash or Qwen4.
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
    /// Context rows the sequence state is sized for (default 4096, at most
    /// the model's `max_position_embeddings`); refused when it does not fit.
    #[arg(long, value_parser = clap::value_parser!(u64).range(1..))]
    pub context: Option<u64>,
    #[arg(long)]
    pub system: Option<String>,
    /// Answer this one prompt and exit. Without it, lines are read from stdin
    /// until end of input and the conversation is kept.
    #[arg(long)]
    pub prompt: Option<String>,
    #[arg(long, value_enum, default_value_t = ChatNumerics::F32)]
    pub numerics: ChatNumerics,
    /// Add long reductions in the fixed parallel order instead of one
    /// left-to-right chain (4-bit pack only; changes logits).
    #[arg(long)]
    pub parallel_sum: bool,
    /// Bit-exact kernels and the summation order asked for. The default reads
    /// prompts with faster, inexact int8 kernels, decodes with exact ones (and
    /// takes `--parallel-sum` on a 4-bit pack).
    #[arg(long)]
    pub precise: bool,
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
    /// Draft one token ahead with the checkpoint's multi-token-prediction
    /// head and check it in the same step (Qwen4, greedy only).
    #[arg(long)]
    pub mtp_draft: bool,
    /// Draft only when the head's top probability reaches this.
    #[arg(long, default_value_t = 0.0, requires = "mtp_draft")]
    pub mtp_tau: f32,
    /// Draft up to this many rows per walk, each further one from the head's
    /// own streams for the row before it.
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..=3), requires = "mtp_draft")]
    pub mtp_depth: u32,
    /// Draft a second or later row only when the head's top probability
    /// reaches this; the first row that does not ends the walk's drafts.
    #[arg(long, default_value_t = 0.0, requires = "mtp_draft")]
    pub mtp_p_min: f32,
}

/// The draft policy `--mtp-draft`, `--mtp-tau`, `--mtp-depth` and
/// `--mtp-p-min` select.
pub(crate) const fn draft_of(
    mtp_draft: bool,
    tau: f32,
    depth: u32,
    p_min: f32,
) -> Option<DraftPolicy> {
    if mtp_draft {
        Some(DraftPolicy { tau, p_min, depth })
    } else {
        None
    }
}

/// The summation order a `--parallel-sum` flag selects.
pub(crate) const fn summation_of(parallel_sum: bool) -> Summation {
    if parallel_sum {
        Summation::Parallel
    } else {
        Summation::Sequential
    }
}

/// The arithmetic a `--precise` flag selects: fast unless asked.
pub(crate) const fn arithmetic_of(precise: bool) -> LinearArithmetic {
    if precise {
        LinearArithmetic::Precise
    } else {
        LinearArithmetic::Fast
    }
}

/// The summation order a run uses: fast arithmetic takes the parallel order
/// wherever the plan allows it (packed experts), else the order asked for.
pub(crate) fn resolved_summation(
    arithmetic: LinearArithmetic,
    asked: Summation,
    holds_packed_experts: bool,
) -> Summation {
    match arithmetic {
        LinearArithmetic::Fast if holds_packed_experts => Summation::Parallel,
        LinearArithmetic::Fast | LinearArithmetic::Precise => asked,
    }
}

impl ChatArgs {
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

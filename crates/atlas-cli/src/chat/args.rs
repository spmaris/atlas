use std::{num::NonZeroUsize, path::PathBuf};

use atlas_core::{LinearArithmetic, Summation};
use atlas_runtime::{
    DraftPolicy, GenerationRequest, MAX_DRAFT_DEPTH, SamplingConfig, TokenSelection,
};
use clap::{Args, ValueEnum};

use crate::error::CliError;
use crate::gguf_model::ModelFiles;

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

/// How drafting chooses the number of rows per walk.
#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
pub enum DraftChoice {
    /// The `--mtp-tau` and `--mtp-p-min` thresholds, up to `--mtp-depth` rows
    /// (default 1).
    Fixed,
    /// Chosen per walk from the head's confidence and what the run has shown,
    /// up to `--mtp-depth` rows (default 3); the thresholds do not apply.
    Adaptive,
}

impl DraftChoice {
    /// The name the option and the reports use.
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::Fixed => "fixed",
            Self::Adaptive => "adaptive",
        }
    }
}

#[derive(Args, Debug)]
pub struct ChatArgs {
    /// Checkpoint directory (config.json, the tokenizer and
    /// model.safetensors.index.json). The model family is read from the
    /// `model_type` of config.json: DeepSeek-V4-Flash, DeepSeek-V4.1-Flash
    /// (text only) or Qwen4. A GGUF file of either DeepSeek model (its
    /// first part) also works, with tokenizer.json beside it.
    #[arg(long)]
    pub checkpoint: PathBuf,
    /// GGUF file with the n-gram tables of a DeepSeek-V4.1 GGUF file, if they
    /// are not in one of its parts or another table is to be used.
    #[arg(long, value_name = "FILE")]
    pub ple: Option<PathBuf>,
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
    /// Draft tokens ahead with the checkpoint's multi-token-prediction head
    /// and check them in the same step (Qwen4, greedy only).
    #[arg(long)]
    pub mtp_draft: bool,
    /// Draft only when the head's top probability reaches this (default 0).
    /// Selects the fixed policy unless `--draft-policy` says otherwise.
    #[arg(long, requires = "mtp_draft")]
    pub mtp_tau: Option<f32>,
    /// Draft up to this many rows per walk, each further one from the head's
    /// own streams for the row before it (default 3 under the adaptive
    /// policy, 1 under the fixed one).
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..=3), requires = "mtp_draft")]
    pub mtp_depth: Option<u32>,
    /// Draft a second or later row only when the head's top probability
    /// reaches this (default 0); the first row that does not ends the walk's
    /// drafts. Selects the fixed policy unless `--draft-policy` says otherwise.
    #[arg(long, requires = "mtp_draft")]
    pub mtp_p_min: Option<f32>,
    /// How the number of drafted rows per walk is chosen: adaptive, or fixed
    /// when `--mtp-tau` or `--mtp-p-min` is given.
    #[arg(long, value_enum, requires = "mtp_draft")]
    pub draft_policy: Option<DraftChoice>,
}

/// How a `--mtp-draft` run drafts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Drafting {
    pub policy: DraftPolicy,
    pub choice: DraftChoice,
}

impl Drafting {
    /// `request`, drafting this way.
    pub(crate) const fn apply(self, request: GenerationRequest) -> GenerationRequest {
        request
            .with_draft_policy(self.policy)
            .with_draft_adaptive(matches!(self.choice, DraftChoice::Adaptive))
    }
}

/// The drafting `--mtp-draft`, `--draft-policy`, `--mtp-tau`, `--mtp-depth`
/// and `--mtp-p-min` select, `None` for an option not given. The policy is
/// adaptive unless it is named or a threshold, which only the fixed one reads,
/// is given.
pub(crate) fn draft_of(
    mtp_draft: bool,
    choice: Option<DraftChoice>,
    tau: Option<f32>,
    depth: Option<u32>,
    p_min: Option<f32>,
) -> Result<Option<Drafting>, CliError> {
    if !mtp_draft {
        return Ok(None);
    }
    let thresholds = tau.is_some() || p_min.is_some();
    let choice = match choice {
        Some(DraftChoice::Adaptive) if thresholds => {
            return Err(CliError::DraftThresholdsWithAdaptive);
        }
        Some(choice) => choice,
        None if thresholds => DraftChoice::Fixed,
        None => DraftChoice::Adaptive,
    };
    let depth = depth.unwrap_or(match choice {
        DraftChoice::Fixed => 1,
        DraftChoice::Adaptive => MAX_DRAFT_DEPTH,
    });
    Ok(Some(Drafting {
        policy: DraftPolicy {
            tau: tau.unwrap_or(0.0),
            p_min: p_min.unwrap_or(0.0),
            depth,
        },
        choice,
    }))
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
    pub(crate) fn files(&self) -> ModelFiles<'_> {
        ModelFiles::new(&self.checkpoint, self.ple.as_ref())
    }

    pub(crate) fn drafting(&self) -> Result<Option<Drafting>, CliError> {
        draft_of(
            self.mtp_draft,
            self.draft_policy,
            self.mtp_tau,
            self.mtp_depth,
            self.mtp_p_min,
        )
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

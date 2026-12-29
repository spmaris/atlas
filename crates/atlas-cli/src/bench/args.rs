use std::path::PathBuf;

use clap::Args;

use crate::gguf_model::ModelFiles;
use crate::{
    chat::args::{ChatBackend, ChatNumerics, DraftChoice, Drafting, draft_of},
    error::CliError,
};

/// Greedy generation over a fixed prompt set, written to a JSON report.
#[derive(Args, Debug)]
pub struct BenchArgs {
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
    /// Most tokens one answer may generate.
    #[arg(long, default_value_t = 96, value_parser = clap::value_parser!(u64).range(1..))]
    pub max_new_tokens: u64,
    /// Prompt file, one prompt per non-empty line, `#` lines are comments.
    /// Without it the built-in set runs.
    #[arg(long)]
    pub prompts: Option<PathBuf>,
    /// Context rows the sequence state is sized for (default 4096, at most
    /// the model's `max_position_embeddings`); refused when it does not fit.
    #[arg(long, value_parser = clap::value_parser!(u64).range(1..))]
    pub context: Option<u64>,
    /// Times every prompt runs.
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u64).range(1..))]
    pub repeats: u64,
    /// Generated tokens before the warm statistics start counting.
    #[arg(long, default_value_t = 40)]
    pub warmup_tokens: u64,
    /// Where the JSON report is written.
    #[arg(long)]
    pub output: PathBuf,
    /// Decode this many prompts together, one token of each per step
    /// (Qwen4); 1 runs each prompt alone.
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u64).range(1..))]
    pub streams: u64,
    /// With `--streams`, skip decoding each stream alone to compare tokens.
    #[arg(long)]
    pub skip_alone_check: bool,
    /// Decode each prompt twice: plainly, then with every step carrying two
    /// rows of the sequence, the second one fed the token the plain run picked
    /// next; reports both step latencies and fails when the tokens differ (Qwen4).
    #[arg(long)]
    pub pair_rows: bool,
    /// Draft tokens ahead with the checkpoint's multi-token-prediction head
    /// and check them in the same step (Qwen4); also generates each prompt
    /// plainly and fails when any step differs.
    #[arg(long, conflicts_with = "pair_rows")]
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
    /// Let the draft head choose only among the token ids in this file, one per
    /// line, `#` lines are comments. The generated tokens do not change.
    #[arg(long, requires = "mtp_draft")]
    pub mtp_draft_vocab: Option<PathBuf>,
    /// How the number of drafted rows per walk is chosen: adaptive, or fixed
    /// when `--mtp-tau` or `--mtp-p-min` is given.
    #[arg(long, value_enum, requires = "mtp_draft")]
    pub draft_policy: Option<DraftChoice>,
    /// Skip the per-step FNV digest of the full logits. Token digests are
    /// unaffected.
    #[arg(long)]
    pub no_logits_digest: bool,
    /// Compare every repeat of a prompt step by step with its first repeat
    /// (selected token, selected logit, logits digest) and print one line per
    /// deviating generation with the card's sensors, plus a summary line. The
    /// exit status does not depend on the result. Needs the logits digests and
    /// one stream (plain generation or `--mtp-draft`).
    #[arg(long)]
    pub transient_check: bool,
    /// Keep the keys and values of exactly this many attention layers in pinned
    /// host memory, even where everything fits the device. For measurements.
    #[arg(long, value_name = "N", hide = true)]
    pub host_attention_layers: Option<u64>,
}

impl BenchArgs {
    /// Refuses `--host-attention-layers` with what runs without such layers.
    pub(crate) fn check_host_attention_layers(&self) -> Result<(), CliError> {
        if self.host_attention_layers.is_none() {
            return Ok(());
        }
        let refused = [
            (self.backend == ChatBackend::Cpu, "--backend rocm"),
            (self.streams > 1, "--streams 1"),
            (self.mtp_draft, "a run without --mtp-draft"),
            (self.pair_rows, "a run without --pair-rows"),
        ];
        match refused.into_iter().find(|(applies, _)| *applies) {
            Some((_, needed)) => Err(CliError::HostLayersOption(needed)),
            None => Ok(()),
        }
    }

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
}

/// Diffs two reports; fails when their generated tokens differ.
#[derive(Args, Debug)]
pub struct BenchCompareArgs {
    pub base: PathBuf,
    pub new: PathBuf,
}

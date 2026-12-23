use std::path::PathBuf;

use clap::{Args, ValueEnum};

use crate::chat::args::{ChatBackend, ChatNumerics};

/// How drafting chooses the number of rows per walk.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, ValueEnum)]
pub enum DraftChoice {
    /// The `--mtp-tau` and `--mtp-p-min` thresholds.
    #[default]
    Fixed,
    /// Chosen per walk from the head's confidence and what the run has shown,
    /// up to `--mtp-depth` rows; the thresholds do not apply.
    Adaptive,
}

/// Greedy generation over a fixed prompt set, written to a JSON report.
#[derive(Args, Debug)]
pub struct BenchArgs {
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
    /// Draft one token ahead with the checkpoint's multi-token-prediction
    /// head and check it in the same step (Qwen4); also generates each prompt
    /// plainly and fails when any step differs.
    #[arg(long, conflicts_with = "pair_rows")]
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
    /// Let the draft head choose only among the token ids in this file, one per
    /// line, `#` lines are comments. The generated tokens do not change.
    #[arg(long, requires = "mtp_draft")]
    pub mtp_draft_vocab: Option<PathBuf>,
    /// How the number of drafted rows per walk is chosen.
    #[arg(long, value_enum, default_value_t = DraftChoice::Fixed, requires = "mtp_draft")]
    pub draft_policy: DraftChoice,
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
}

/// Diffs two reports; fails when their generated tokens differ.
#[derive(Args, Debug)]
pub struct BenchCompareArgs {
    pub base: PathBuf,
    pub new: PathBuf,
}

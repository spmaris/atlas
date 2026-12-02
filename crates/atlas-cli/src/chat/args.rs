use std::path::PathBuf;

use clap::{Args, ValueEnum};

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
}

use std::path::PathBuf;

use clap::Args;

use crate::chat::args::{ChatBackend, ChatNumerics};

/// Serve a checkpoint over an OpenAI-style HTTP chat API.
#[derive(Args, Debug)]
pub struct ServeArgs {
    /// Checkpoint directory or DeepSeek-V4 GGUF file; its name is the served
    /// model id.
    #[arg(long)]
    pub checkpoint: PathBuf,
    #[arg(long, value_enum)]
    pub backend: ChatBackend,
    /// Device ordinal on the selected backend.
    #[arg(long, default_value_t = 0)]
    pub select: u32,
    #[arg(long, value_enum, default_value_t = ChatNumerics::F32)]
    pub numerics: ChatNumerics,
    /// Parallel (pairwise) summation instead of sequential.
    #[arg(long)]
    pub parallel_sum: bool,
    /// Bit-exact kernels and the summation order asked for. The default reads
    /// prompts with faster, inexact int8 kernels, decodes with exact ones (and
    /// takes `--parallel-sum` on a 4-bit pack).
    #[arg(long)]
    pub precise: bool,
    /// KV rows one sequence holds (prompt plus reply), per stream; defaults as in chat.
    #[arg(long, value_parser = clap::value_parser!(u64).range(1..))]
    pub context: Option<u64>,
    /// Address to bind; anything but loopback is reachable without authentication.
    #[arg(long, default_value = "127.0.0.1")]
    pub host: String,
    #[arg(long, default_value_t = 8080)]
    pub port: u16,
    /// Generations decoded together (Qwen4 only); 1 runs one at a time and
    /// reuses the prompt prefix of the previous request.
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u64).range(1..=64))]
    pub streams: u64,
    /// Requests that may wait behind the running ones; more are refused with 429.
    #[arg(long, default_value_t = 32, value_parser = clap::value_parser!(u64).range(1..=4096))]
    pub queue: u64,
    /// Reply tokens when a request names no max_tokens (cut to the context left).
    #[arg(long, default_value_t = 1024, value_parser = clap::value_parser!(u64).range(1..))]
    pub default_max_tokens: u64,
}

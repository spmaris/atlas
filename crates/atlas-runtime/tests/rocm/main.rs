#![cfg(feature = "rocm")]

mod compressor_only_generation;
mod deepseek_adapter_forward;
mod deepseek_reuse;
mod deepseek_reuse_real;
mod forward_hyper_connection;
mod forward_latent_attention;
mod forward_synthetic;
mod generation_synthetic;
mod indexed_generation;
mod kv_cache_attention;
mod qwen4_chunk_real;
mod qwen4_e2m1;
mod qwen4_e2m1_bench;
mod qwen4_experts;
mod qwen4_indexed;
mod qwen4_linear_bench;
mod qwen4_long;
mod qwen4_profile;
mod qwen4_profile_report;
mod qwen4_q4;
mod qwen4_quality;
mod qwen4_reuse;
mod qwen4_reuse_real;
mod window_only_generation;
mod window_only_prompt;

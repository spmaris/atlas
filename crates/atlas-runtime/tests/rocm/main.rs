#![cfg(feature = "rocm")]

mod compressor_only_generation;
mod deepseek_adapter_forward;
mod forward_hyper_connection;
mod forward_latent_attention;
mod forward_synthetic;
mod generation_synthetic;
mod indexed_generation;
mod kv_cache_attention;
mod window_only_generation;
mod window_only_prompt;

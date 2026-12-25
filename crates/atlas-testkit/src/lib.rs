#![recursion_limit = "256"]
//! This crate is dev-only: other crates may list it solely under
//! `[dev-dependencies]`.
//!
//! It must NEVER depend on `atlas-runtime` or any `atlas-backend*` crate. The unit tests
//! of `atlas-runtime` link this crate, and a dependency path back to
//! `atlas-runtime` would give those tests two distinct copies of its types.

pub mod backend;
pub mod deepseek_adapter_fixture;
pub mod deepseek_gguf_fixture;
pub mod deepseek_v41_chat_fixture;
pub mod deepseek_v41_engine_fixture;
pub mod deepseek_v41_fixture;
pub mod deepseek_v41_gguf_fixture;
pub mod deepseek_v41_tiny_fixture;
pub mod dense_matrix_cases;
pub mod engram_fixture;
pub mod forward_fixture;
pub mod gguf_writer;
pub mod hc_fixture;
pub mod latent_fixture;
pub mod qwen4_fixture;

#[track_caller]
pub fn ok<T, E: std::fmt::Debug>(result: Result<T, E>) -> T {
    match result {
        Ok(value) => value,
        Err(error) => panic!("unexpected error: {error:?}"),
    }
}

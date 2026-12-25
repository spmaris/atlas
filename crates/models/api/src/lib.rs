#![allow(
    clippy::question_mark,
    reason = "Atlas requires explicit match-based Result propagation at subsystem boundaries"
)]

mod adapter;
mod error;
mod gguf_names;
mod gguf_settings;
mod scoring;
pub mod tensor_spec;

pub use adapter::ModelAdapter;
pub use error::ModelError;
pub use gguf_names::{GgufName, GgufNames, GgufTensorMap};
pub use gguf_settings::{GgufSettings, GgufSettingsError, gguf_vocabulary_size};
pub use scoring::DeepSeekScoringFunction;

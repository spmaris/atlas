#![allow(
    clippy::question_mark,
    reason = "Atlas requires explicit match-based Result propagation at subsystem boundaries"
)]

mod adapter;
mod error;
mod scoring;
pub mod tensor_spec;

pub use adapter::ModelAdapter;
pub use error::ModelError;
pub use scoring::DeepSeekScoringFunction;

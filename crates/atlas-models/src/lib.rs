#![allow(
    clippy::question_mark,
    reason = "Atlas requires explicit match-based Result propagation at subsystem boundaries"
)]

mod adapter;
mod error;
mod tensor_spec;

pub mod deepseek_v4;
pub mod synthetic;

pub use adapter::ModelAdapter;
pub use error::ModelError;

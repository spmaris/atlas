#![allow(
    clippy::question_mark,
    reason = "Atlas requires explicit match-based Result propagation at subsystem boundaries"
)]

pub const ROCM_BACKEND: atlas_backend::BackendKind = atlas_backend::BackendKind::new("rocm");

#[cfg(feature = "rocm")]
mod hip;
#[cfg(feature = "rocm")]
pub use hip::*;

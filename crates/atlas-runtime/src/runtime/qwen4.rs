//! Plan-driven forward pass of the Qwen4 operation shapes (low-rank hyper
//! connections, gated delta-net and grouped attention mixers, n-gram
//! embeddings, fused-gate-up experts with a gated shared expert).

mod forward;
mod indexer;
mod kernels;
mod lifecycle;
mod linear_group;
mod mark;
mod mixer;
mod moe;
mod ngram;
mod packed;
mod retained;
mod row;
mod rows;
mod state;

pub(crate) use retained::{Held, RetainedSequence};
pub use state::Qwen4State;

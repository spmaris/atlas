//! Plan-driven forward pass of the Qwen4 operation shapes (low-rank hyper
//! connections, gated delta-net and grouped attention mixers, n-gram
//! embeddings, fused-gate-up experts with a gated shared expert).

mod forward;
mod indexer;
mod kernels;
mod lifecycle;
mod linear_group;
mod mixer;
mod moe;
mod ngram;
mod packed;
mod state;

pub use state::Qwen4State;

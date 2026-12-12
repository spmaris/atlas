//! Plan-driven forward pass of the Qwen4 operation shapes (low-rank hyper
//! connections, gated delta-net and grouped attention mixers, n-gram
//! embeddings, fused-gate-up experts with a gated shared expert).

mod attention_rows;
mod experts_device;
mod experts_rows;
mod forward;
mod gather;
mod indexer;
mod kernels;
mod lifecycle;
mod linear_group;
mod linear_mixed;
mod mark;
mod mixer;
mod moe;
mod ngram;
mod ngram_rows;
mod packed;
mod reads;
mod retained;
mod row;
mod rows;
mod rows_tail;
mod state;
mod streams;

pub(crate) use retained::{Held, RetainedSequence};
pub use state::Qwen4State;
pub use streams::{Qwen4Streams, StreamToken};

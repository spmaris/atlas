//! Scalar reference forward of the Qwen4-35B-A3B text model: one sequence,
//! token-by-token recurrent form (GDN state, conv tails, PLE history, KV cache
//! of the full-attention layers), context at most `indexer_budget` (2048)
//! tokens. Semantics follow the numpy reference (`qwen4_ref.py`) and upstream
//! `modeling_qwen4_moe.py`.
//!
//! Accumulation order (f32 everywhere, never f64, no fused multiply-add): every
//! dot product, sum and mean adds its terms plainly left to right starting
//! from `0.0`; each product is rounded to f32 before it is added. `mean` is
//! that sum divided by the count. Softmax sums over the key axis in ascending
//! order. Mat-vec products process several output rows at once but each
//! output keeps its own left-to-right chain, so the result is identical to a
//! one-row-at-a-time loop.
//!
//! Precision modes: `Bf16` rounds (round-to-nearest-even) after every
//! operation whose PyTorch result is a bf16 tensor, `F32` rounds nothing.
pub mod attention;
pub mod config;
pub mod gated_delta_net;
pub mod hyper_connection;
pub mod math;
pub mod model;
pub mod moe;
pub mod norms;
pub mod packed;
pub mod ple;
pub mod ple_hash;
pub mod rope;
pub mod weights;

pub use config::Qwen4Config;
pub use math::{Precision, Summation};
pub use model::{Qwen4Model, Qwen4State, StageData, StepOutput};

#[cfg(test)]
mod tests;

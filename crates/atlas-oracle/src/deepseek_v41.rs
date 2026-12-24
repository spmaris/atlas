//! Scalar reference of the DeepSeek-V4.1-Flash text model, written from the
//! official `inference/model.py`, `kernel.py`, `engram.py` and `convert.py`.
//! Line references (`model.py:NNN`) are to those files at repository commit
//! `1589ebaa`. Drafting (`mtp.*`) and vision are not covered.
//!
//! Two evaluation paths, as in the reference: a first chunk of any length at
//! position 0, processed layer by layer, and single-token steps after it that
//! use the window ring, the compressor tail and the stored compressed rows.
//!
//! Numerics: everything is f32. Under `UpstreamQat` the activation
//! quantisers run and every tensor that is BF16 in the reference is rounded
//! to BF16; `F32` leaves both out, so only the stored weights are quantised.
//! Sums run left to right; quantised products sum blocks of 32 columns first,
//! as the reference kernels do.
//!
//! Choices where the reference leaves the result open:
//! * Equal scores in any top-k (index rows, candidate blocks, experts) resolve
//!   to the lower index; `torch.topk` does not define an order.
//! * Attention visits keys oldest first, window before compressed rows, with
//!   absent slots left out. The reference kernel visits them in blocks of 64
//!   slots including absent ones, so for contexts that have not filled the
//!   window and use more than 64 slots its block borders differ.
#![allow(
    clippy::question_mark,
    reason = "Atlas requires explicit match-based Result propagation at subsystem boundaries"
)]

pub mod attention;
pub mod compressor;
pub mod config;
pub mod engram;
pub mod hashing;
pub mod hyper_connection;
pub mod indexer;
pub mod loading;
pub mod math;
pub mod matrix;
pub mod model;
pub mod moe;
pub mod numpy_rng;
pub mod quantisers;
pub mod roles;
pub mod trace;

pub use config::DeepSeekV41Config;
pub use hashing::TokenClasses;
pub use model::{DeepSeekV41Model, DeepSeekV41State};
pub use trace::{LayerTrace, PositionTrace};

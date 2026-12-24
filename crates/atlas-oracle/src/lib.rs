//! Hard independence rule: this crate must never depend on any `atlas-*` crate
//! and no module below imports `atlas_*` crates. The
//! SafeTensors reader, every number-format codec and every operator is a
//! scalar translation of `inference/model.py`, `inference/kernel.py` and
//! `inference/convert.py`. Only `std` and `serde_json` are used.
pub mod attention_sequence;
pub mod compressor;
pub mod config;
pub mod deepseek_v41;
pub mod error;
pub mod formats;
pub mod indexer;
pub mod model;
pub mod ops;
pub mod qwen4;
pub mod rotate_quant;
pub mod safetensors;
pub mod sequence;
pub mod summary;
pub mod synthetic;

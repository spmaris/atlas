//! Hard independence rule: this crate must never depend on any `atlas-*` crate
//! and no module below imports `atlas_*` crates. The
//! SafeTensors reader, every number-format codec and every operator is a
//! scalar translation of `inference/model.py`, `inference/kernel.py` and
//! `inference/convert.py`. Only `std` and `serde_json` are used.
pub mod config;
pub mod error;
pub mod formats;
pub mod model;
pub mod ops;
pub mod safetensors;
pub mod summary;
pub mod synthetic;

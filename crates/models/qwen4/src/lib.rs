#![allow(
    clippy::question_mark,
    reason = "Atlas requires explicit match-based Result propagation at subsystem boundaries"
)]

mod config;
mod config_view;
mod declare;
mod declare_mixers;
mod dense_int8;
mod expert_format;
mod inventory;
mod names;
mod ngram;
mod plan;
mod summary;

pub use config::{Qwen4Config, Qwen4LayerKind};
pub use declare::Qwen4TensorEntry;
pub use dense_int8::Qwen4DenseInt8;
pub use expert_format::Qwen4ExpertFormat;
pub use inventory::{
    NON_TEXT_PREFIXES, draft_tensor_inventory_with_int8, resolve_tensor_inventory,
    resolve_tensor_inventory_for, resolve_tensor_inventory_with_int8, tensor_inventory,
    tensor_inventory_for, tensor_inventory_with_int8, weight_groups, weight_groups_for,
    weight_groups_with_int8,
};
pub use ngram::NgramGeometry;
pub use plan::Qwen4Adapter;
pub use summary::{
    Qwen4WeightSummary, weight_summary, weight_summary_for, weight_summary_with_int8,
};

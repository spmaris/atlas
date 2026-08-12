#![allow(
    clippy::question_mark,
    reason = "Atlas requires explicit match-based Result propagation at subsystem boundaries"
)]

mod error;
mod index;
mod manifest;
mod safetensors_header;
mod unique_map;

pub use error::CheckpointError;
pub use index::{
    CheckpointIndex, CheckpointSource, IndexedTensor, OwnedTensorPayload, ShardId, ShardInfo,
    TensorLocation,
};

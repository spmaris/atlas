#![allow(
    clippy::question_mark,
    reason = "Atlas requires explicit match-based Result propagation at subsystem boundaries"
)]

mod error;
mod index;
mod manifest;
mod payload;
mod payload_buffer;
mod payload_read;
mod quant_manifest;
mod safetensors_header;
mod unique_map;

pub use error::CheckpointError;
pub use index::{
    CheckpointIndex, CheckpointSource, IndexedTensor, PayloadRangeRequest, ShardId, ShardInfo,
    TensorLocation,
};
pub use payload::OwnedTensorPayload;
pub use payload_buffer::{PayloadBuffer, PayloadReadTiming};
pub use quant_manifest::{QuantManifest, read_quant_manifest};

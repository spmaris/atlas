#![allow(
    clippy::question_mark,
    reason = "Atlas requires explicit match-based Result propagation at subsystem boundaries"
)]

mod error;
mod gguf;
mod index;
mod manifest;
mod payload;
mod payload_buffer;
mod payload_read;
mod quant_manifest;
mod rearrange;
mod safetensors_header;
mod unique_map;

pub use error::CheckpointError;
pub use gguf::{
    GgmlType, Gguf, GgufError, GgufLayout, GgufMetadata, GgufTensor, GgufValue, GgufView,
};
pub use index::{
    CheckpointIndex, CheckpointSource, IndexedTensor, PayloadRangeRequest, ShardId, ShardInfo,
    SharedPairRequest, TensorLocation, TimedPayload,
};
pub use payload::OwnedTensorPayload;
pub use payload_buffer::{PayloadBuffer, PayloadReadTiming};
pub use quant_manifest::{QuantManifest, read_quant_manifest};

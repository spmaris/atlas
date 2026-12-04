#![allow(
    clippy::question_mark,
    reason = "Atlas requires explicit match-based Result propagation at subsystem boundaries"
)]

mod attention;
mod backend;
mod block_scaled_fp8;
mod compressor_pool;
mod device;
mod device_copy;
mod device_memory;
mod elementwise;
mod embedding;
mod error;
mod expert;
mod hadamard_fp4;
mod hyper_connection;
mod indexer_score;
mod latent_attention;
mod linear;
mod model_backend;
mod normalization;
mod numerical;
mod overlapped_compressor_pool;
mod packed_f4;
mod prefix_attention;
mod quantization;
mod readback;
mod rotary;
mod routing;
mod row_gather;
mod selection;

pub mod implementer;

pub use attention::SingleTokenAttentionExecutionBackend;
pub use backend::DeviceDiscovery;
pub use block_scaled_fp8::{BlockScaledFp8Geometry, BlockScaledFp8LinearBackend};
pub use compressor_pool::{CompressorPoolExecutionBackend, CompressorPoolGeometry};
pub use device::{BackendKind, DeviceId, DeviceInfo, DeviceKind, DeviceSelection, MemoryModel};
pub use device_copy::DeviceCopyExecutionBackend;
pub use device_memory::{DeviceAllocation, DeviceMemoryBackend, DeviceMemoryOperation};
pub use elementwise::ResidualExecutionBackend;
pub use embedding::{
    DeviceAllocationView, DeviceAllocationViewMut, EmbeddingExecutionBackend,
    EmbeddingExecutionOperation,
};
pub use error::BackendError;
pub use expert::{
    GatedProductExecutionBackend, MultiplyExecutionBackend, ScaleExecutionBackend,
    SiluExecutionBackend,
};
pub use hadamard_fp4::{
    FP4_QUANT_BLOCK, HadamardFp4ExecutionBackend, HadamardFp4Geometry, IndexerNumerics,
    MAX_HADAMARD_ROW,
};
pub use hyper_connection::{
    HyperConnectionExecutionBackend, HyperConnectionGeometry, StreamCollapseGeometry,
};
pub use indexer_score::{IndexerScoreExecutionBackend, IndexerScoreGeometry};
pub use latent_attention::{
    MAX_TAIL_ROTARY_PAIRS, SinkAttentionExecutionBackend, SinkAttentionGeometry,
    TailRotaryExecutionBackend, TailRotaryGeometry, UnweightedRmsGeometry,
    UnweightedRmsNormalizationExecutionBackend, YarnParameters,
};
pub use linear::{LinearExecutionBackend, LinearExecutionOperation, LinearGeometry, LinearSpan};
pub use model_backend::ModelBackend;
pub use normalization::RmsNormalizationExecutionBackend;
pub use numerical::{
    NumericalExecutionOperation, NumericalGeometryFailure, NumericalOperand, NumericalPrimitive,
};
pub use overlapped_compressor_pool::{
    OverlappedCompressorPoolExecutionBackend, OverlappedCompressorPoolGeometry, PreviousPoolGroup,
};
pub use packed_f4::{PackedF4ExecutionBackend, PackedF4Geometry};
pub use prefix_attention::{PrefixAttentionExecutionBackend, PrefixAttentionGeometry};
pub use quantization::{
    ActivationQuantizationExecutionBackend, ActivationQuantizationGeometry,
    Bf16RoundingExecutionBackend, Bf16RoundingGeometry, KvFakeQuantizationExecutionBackend,
    KvFakeQuantizationGeometry,
};
pub use readback::BoundedF32ReadbackBackend;
pub use rotary::{RotaryExecutionBackend, RotaryParameters};
pub use routing::{RouterReadbackOperation, RouterScoreReadbackBackend};
pub use row_gather::{MAX_GATHER_ROWS, RowGatherExecutionBackend, RowGatherGeometry};
pub use selection::select_device;

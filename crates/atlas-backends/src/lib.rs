#![allow(
    clippy::question_mark,
    reason = "Atlas requires explicit match-based Result propagation at subsystem boundaries"
)]

mod attention;
mod block_scaled_fp8;
mod expert;
mod hyper_connection;
mod latent_attention;
mod packed_f4;
mod quantization;
pub use block_scaled_fp8::{BlockScaledFp8Geometry, BlockScaledFp8LinearBackend};
pub use expert::{MultiplyExecutionBackend, ScaleExecutionBackend, SiluExecutionBackend};
pub use hyper_connection::{
    HyperConnectionExecutionBackend, HyperConnectionGeometry, StreamCollapseGeometry,
};
pub use latent_attention::{
    MAX_TAIL_ROTARY_PAIRS, SinkAttentionExecutionBackend, SinkAttentionGeometry,
    TailRotaryExecutionBackend, TailRotaryGeometry, UnweightedRmsGeometry,
    UnweightedRmsNormalizationExecutionBackend, YarnParameters,
};
pub use packed_f4::{PackedF4ExecutionBackend, PackedF4Geometry};
pub use quantization::{
    ActivationQuantizationExecutionBackend, ActivationQuantizationGeometry,
    Bf16RoundingExecutionBackend, Bf16RoundingGeometry, KvFakeQuantizationExecutionBackend,
    KvFakeQuantizationGeometry,
};
mod backend;
mod elementwise;
mod normalization;
mod numerical;
mod readback;
mod rotary;
mod routing;
pub use attention::SingleTokenAttentionExecutionBackend;
pub use elementwise::ResidualExecutionBackend;
pub use normalization::RmsNormalizationExecutionBackend;
pub use numerical::{
    NumericalExecutionOperation, NumericalGeometryFailure, NumericalOperand, NumericalPrimitive,
};
pub use readback::BoundedF32ReadbackBackend;
pub use rotary::{RotaryExecutionBackend, RotaryParameters};
pub use routing::{RouterReadbackOperation, RouterScoreReadbackBackend};
mod cpu;
mod device;
mod device_memory;
mod embedding;
mod error;
mod linear;
mod reference_memory;
mod selection;

#[cfg(feature = "rocm")]
mod rocm;

pub use backend::DeviceDiscovery;
pub use cpu::CpuBackend;
pub use device::{BackendKind, DeviceId, DeviceInfo, DeviceKind, DeviceSelection};
pub use device_memory::{DeviceAllocation, DeviceMemoryBackend, DeviceMemoryOperation};
pub use embedding::{
    DeviceAllocationView, DeviceAllocationViewMut, EmbeddingExecutionBackend,
    EmbeddingExecutionOperation,
};
pub use error::BackendError;
pub use linear::{LinearExecutionBackend, LinearExecutionOperation, LinearGeometry, LinearSpan};
pub use reference_memory::{
    AllocationSerial, DeviceMemoryEvent, DeviceMemoryOutcome, ReferenceAllocation,
    ReferenceDeviceMemory, ReferenceEvent, ReferenceFaultPlan, ReferenceMemoryProbe,
    ReferenceOperation, ReleaseKind,
};
pub use selection::select_device;

#[cfg(feature = "rocm")]
pub use rocm::{RocmAllocation, RocmBackend, RocmDeviceMemory};

#![allow(
    clippy::question_mark,
    reason = "Atlas requires explicit match-based Result propagation at subsystem boundaries"
)]

mod block_scaled_fp8;
mod compressor_pool;
mod cpu;
mod engram;
mod hyper_connection;
mod indexer;
mod latent_attention;
mod memory;
mod packed_f4;
mod prefix_attention;
mod quantization;
mod qwen4;

pub use cpu::{CPU_BACKEND, CpuBackend};
pub use memory::{
    AllocationSerial, DeviceMemoryEvent, DeviceMemoryOutcome, ReferenceAllocation,
    ReferenceDeviceMemory, ReferenceEvent, ReferenceFaultPlan, ReferenceMemoryProbe,
    ReferenceOperation, ReleaseKind,
};

#![allow(
    clippy::question_mark,
    reason = "Atlas requires explicit match-based Result propagation at subsystem boundaries"
)]

mod backend;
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

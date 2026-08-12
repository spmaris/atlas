#![allow(
    clippy::question_mark,
    reason = "Atlas requires explicit match-based Result propagation at subsystem boundaries"
)]

mod backend;
mod cpu;
mod device;
mod error;
mod selection;

#[cfg(feature = "rocm")]
mod rocm;

pub use backend::DeviceDiscovery;
pub use cpu::CpuBackend;
pub use device::{BackendKind, DeviceId, DeviceInfo, DeviceKind, DeviceSelection};
pub use error::BackendError;
pub use selection::select_device;

#[cfg(feature = "rocm")]
pub use rocm::RocmBackend;

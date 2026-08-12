use crate::DeviceId;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum BackendError {
    #[error("no devices were discovered")]
    NoDevices,
    #[error("device {id:?} was not found")]
    DeviceNotFound { id: DeviceId },
    #[error("HIP operation {operation} failed with {name} ({status}): {message}")]
    HipStatus {
        operation: &'static str,
        status: i32,
        name: String,
        message: String,
    },
    #[error("ROCm device field {field} is not valid UTF-8")]
    InvalidDeviceText { field: &'static str },
    #[error("ROCm bridge ABI mismatch: expected {expected}, received {actual}")]
    AbiMismatch { expected: u32, actual: u32 },
    #[error("ROCm device count does not fit in host memory")]
    DeviceCountOverflow,
}

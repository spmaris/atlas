use std::collections::TryReserveError;

use crate::{BackendKind, DeviceId, DeviceMemoryOperation};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum BackendError {
    #[error("backend {backend:?} does not provide device memory")]
    UnsupportedMemoryBackend { backend: BackendKind },
    #[error("a device allocation of zero bytes is not meaningful")]
    ZeroByteDeviceAllocation,
    #[error("the device reported success but returned no allocation for {byte_len} bytes")]
    NullDeviceAllocation { byte_len: u64 },
    #[error("HIP device-memory operation {operation:?} failed with {name} ({status}): {message}")]
    HipMemoryStatus {
        operation: DeviceMemoryOperation,
        status: i32,
        name: String,
        message: String,
    },
    #[error("device span {offset}..+{length} overflowed the address space")]
    DeviceSpanOverflow { offset: u64, length: u64 },
    #[error("device span {offset}..+{length} does not fit an allocation of {byte_len} bytes")]
    DeviceSpanOutOfBounds {
        offset: u64,
        length: u64,
        byte_len: u64,
    },
    #[error("device byte length {byte_len} cannot be represented on this host")]
    DeviceLengthConversion { byte_len: u64 },
    #[error("device allocation on {device:?} has already been released")]
    AllocationAlreadyReleased { device: DeviceId },
    #[error("device allocation belongs to {actual:?}, not the bound device {expected:?}")]
    AllocationDeviceMismatch {
        expected: DeviceId,
        actual: DeviceId,
    },
    #[error("reference device memory failed {operation:?} on call {call} by configuration")]
    ReferenceMemoryFault {
        operation: DeviceMemoryOperation,
        call: u64,
    },
    #[error("failed to allocate a {byte_len} byte host buffer")]
    HostBufferAllocationFailed {
        byte_len: u64,
        #[source]
        source: TryReserveError,
    },
    #[error("the reference device-memory journal is already borrowed")]
    ReferenceJournalUnavailable,
    #[error("reference device-memory call counter for {operation:?} overflowed")]
    ReferenceCallCounterOverflow { operation: DeviceMemoryOperation },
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

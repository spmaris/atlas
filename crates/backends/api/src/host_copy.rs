use crate::{
    BackendError, DeviceAllocation, DeviceAllocationView, DeviceId, DeviceMemoryBackend,
    device_memory::device_length_to_usize,
};

/// Copies device bytes to the host unchanged, whatever they stand for. The way
/// back is `DeviceMemoryBackend::populate_device_allocation_from_host`.
pub trait HostCopyBackend: DeviceMemoryBackend {
    /// Fills `destination`, exactly as long as `source`, and returns once the
    /// bytes are there. The caller must `wait` first for work that writes `source`.
    fn copy_device_bytes_to_host(
        &mut self,
        source: DeviceAllocationView<'_, Self::Allocation>,
        destination: &mut [u8],
    ) -> Result<(), BackendError>;
}

/// The bytes to copy, once the view belongs to `device` and fits `destination`.
pub fn validate<A: DeviceAllocation>(
    device: DeviceId,
    source: &DeviceAllocationView<'_, A>,
    destination: &[u8],
) -> Result<u64, BackendError> {
    if source.device_id() != device {
        return Err(BackendError::AllocationDeviceMismatch {
            expected: device,
            actual: source.device_id(),
        });
    }
    let length = match device_length_to_usize(source.length()) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    if length == 0 || length != destination.len() {
        return Err(BackendError::HostCopyLength {
            source_bytes: source.length(),
            destination_bytes: destination.len(),
        });
    }
    Ok(source.length())
}

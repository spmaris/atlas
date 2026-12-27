use super::*;
use atlas_backend::HostCopyBackend;
use atlas_backend::implementer::host_copy;

impl HostCopyBackend for RocmDeviceMemory {
    fn copy_device_bytes_to_host(
        &mut self,
        source: DeviceAllocationView<'_, Self::Allocation>,
        destination: &mut [u8],
    ) -> Result<(), BackendError> {
        let bytes = match host_copy::validate(self.device.id(), &source, destination) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let resource = match source.allocation().resource.as_ref() {
            Some(value) => value,
            None => {
                return Err(BackendError::AllocationAlreadyReleased {
                    device: source.device_id(),
                });
            }
        };
        match bind_device(self.ordinal) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        // SAFETY: the view keeps its live allocation on the bound device borrowed and
        // spans `bytes` bytes inside it. `destination` is uniquely borrowed and exactly
        // that long, and HIP's blocking copy keeps neither pointer after it returns.
        let status = unsafe {
            atlas_hip_copy_d2h_v1(
                destination.as_mut_ptr(),
                resource.pointer,
                source.offset(),
                bytes,
            )
        };
        if status != 0 {
            return Err(hip_memory_status(DeviceMemoryOperation::CopyToHost, status));
        }
        Ok(())
    }
}

use super::host_rows::atlas_hip_host_rows_copy_out_v1;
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
        let pointer = match source.allocation().address() {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        match bind_device(self.ordinal) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        // SAFETY: the view keeps its live allocation on the bound device borrowed and
        // spans `bytes` bytes inside it. `destination` is uniquely borrowed and exactly
        // that long, and neither call keeps a pointer after it returns. The call is
        // chosen by the placement that says what `pointer` is.
        let status = unsafe {
            match source.allocation().placement() {
                AllocationPlacement::Device => {
                    atlas_hip_copy_d2h_v1(destination.as_mut_ptr(), pointer, source.offset(), bytes)
                }
                AllocationPlacement::PinnedHost => atlas_hip_host_rows_copy_out_v1(
                    destination.as_mut_ptr(),
                    pointer,
                    source.offset(),
                    bytes,
                ),
            }
        };
        if status != 0 {
            return Err(hip_memory_status(DeviceMemoryOperation::CopyToHost, status));
        }
        Ok(())
    }
}

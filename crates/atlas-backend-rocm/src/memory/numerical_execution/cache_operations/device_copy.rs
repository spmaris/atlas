use super::super::*;
use atlas_backend::implementer::device_copy::validate_device_copy;

impl DeviceCopyExecutionBackend for RocmDeviceMemory {
    fn execute_device_copy(
        &mut self,
        from: DeviceAllocationView<'_, Self::Allocation>,
        mut to: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        match validate_device_copy(self.device.id(), &from, &to) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let origin = match source(&from) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let offset = to.offset();
        let length = to.length();
        let target = match destination(&mut to) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        match bind_device(self.ordinal) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        // SAFETY: validated equal nonzero spans lie inside two distinct live
        // allocations (a shared and a unique borrow) on the bound device; owners
        // survive the copy and its synchronization.
        let value =
            unsafe { ffi::atlas_hip_device_copy_v1(origin, from.offset(), target, offset, length) };
        status(Primitive::DeviceCopy, Stage::Execute, value)
    }
    fn synchronize_device_copy(&mut self) -> Result<(), BackendError> {
        self.synchronize_numerical(Primitive::DeviceCopy)
    }
}

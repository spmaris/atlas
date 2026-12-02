use super::super::*;
use atlas_backend::implementer::device_copy::validate_device_copy;

impl DeviceCopyExecutionBackend for ReferenceDeviceMemory {
    fn execute_device_copy(
        &mut self,
        from: DeviceAllocationView<'_, Self::Allocation>,
        mut to: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        match validate_device_copy(self.device.id(), &from, &to) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let staged = match source(&from) {
            Ok(bytes) => bytes.to_vec(),
            Err(e) => return Err(e),
        };
        let serial = to.allocation_mut().serial;
        let offset = to.offset();
        let length = to.length();
        match self.numerical_begin(
            Primitive::DeviceCopy,
            Stage::Execute,
            Some(serial),
            offset,
            length,
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        match destination(&mut to) {
            Ok(bytes) => bytes.copy_from_slice(&staged),
            Err(e) => return Err(e),
        }
        self.numerical_finish(
            Primitive::DeviceCopy,
            Stage::Execute,
            Some(serial),
            offset,
            length,
        )
    }
    fn synchronize_device_copy(&mut self) -> Result<(), BackendError> {
        self.numerical_sync(Primitive::DeviceCopy)
    }
}

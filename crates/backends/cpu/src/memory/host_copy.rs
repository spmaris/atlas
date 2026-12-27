use super::*;
use atlas_backend::implementer::host_copy;

impl HostCopyBackend for ReferenceDeviceMemory {
    fn copy_device_bytes_to_host(
        &mut self,
        source: DeviceAllocationView<'_, Self::Allocation>,
        destination: &mut [u8],
    ) -> Result<(), BackendError> {
        let bytes = match host_copy::validate(self.device.id(), &source, destination) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let serial = source.allocation().serial;
        let operation = DeviceMemoryOperation::CopyToHost;
        let call = match Self::next_call(&mut self.copy_to_host_calls, operation) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        if let Some(error) = self.fire_fault(
            self.faults.copy_to_host,
            call,
            operation,
            Some(serial),
            bytes,
        ) {
            return Err(error);
        }
        let data = match source.allocation().resource.as_ref() {
            Some(value) => value,
            None => {
                return Err(BackendError::AllocationAlreadyReleased {
                    device: source.device_id(),
                });
            }
        };
        let start = match device_length_to_usize(source.offset()) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        destination.copy_from_slice(&data[start..start + destination.len()]);
        record_memory(
            &self.journal,
            DeviceMemoryEvent {
                operation,
                allocation: Some(serial),
                offset: source.offset(),
                byte_len: bytes,
                outcome: DeviceMemoryOutcome::Completed,
                release_kind: None,
            },
        )
    }
}

use super::*;

impl DeviceMemoryBackend for ReferenceDeviceMemory {
    type Allocation = ReferenceAllocation;

    fn device(&self) -> &DeviceInfo {
        &self.device
    }

    fn allocate_device_bytes(&mut self, byte_len: u64) -> Result<Self::Allocation, BackendError> {
        self.allocate(byte_len, AllocationPlacement::Device)
    }

    fn populate_device_allocation_from_host(
        &mut self,
        allocation: &mut Self::Allocation,
        destination_offset: u64,
        source: &[u8],
    ) -> Result<(), BackendError> {
        match self.validate_allocation_device(allocation) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        let source_len = match u64::try_from(source.len()) {
            Ok(value) => value,
            Err(_) => {
                return Err(BackendError::DeviceLengthConversion { byte_len: u64::MAX });
            }
        };
        let call = match Self::next_call(
            &mut self.populate_calls,
            DeviceMemoryOperation::PopulateFromHost,
        ) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        if let Some(error) = self.fire_fault(
            self.faults.populate,
            call,
            DeviceMemoryOperation::PopulateFromHost,
            Some(allocation.serial),
            source_len,
        ) {
            return Err(error);
        }
        let byte_len = allocation.byte_len;
        let serial = allocation.serial;
        let resource = match allocation.resource.as_mut() {
            Some(value) => value,
            None => {
                return Err(BackendError::AllocationAlreadyReleased {
                    device: allocation.device,
                });
            }
        };
        let end = match checked_span_end(destination_offset, source_len, byte_len) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let start_index = match device_length_to_usize(destination_offset) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let end_index = match device_length_to_usize(end) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        resource[start_index..end_index].copy_from_slice(source);
        record_memory(
            &self.journal,
            DeviceMemoryEvent {
                operation: DeviceMemoryOperation::PopulateFromHost,
                allocation: Some(serial),
                offset: destination_offset,
                byte_len: source_len,
                outcome: DeviceMemoryOutcome::Completed,
                release_kind: None,
            },
        )
    }

    fn wait(&mut self) -> Result<(), BackendError> {
        let call = match Self::next_call(&mut self.wait_calls, DeviceMemoryOperation::Synchronize) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        if let Some(error) = self.fire_fault(
            self.faults.wait,
            call,
            DeviceMemoryOperation::Synchronize,
            None,
            0,
        ) {
            return Err(error);
        }
        // Reference transfers and launches complete immediately, so a wait has
        // no physical work to await. The event records where the caller waited;
        // what it covered is whatever the timeline shows before it.
        record_memory(
            &self.journal,
            DeviceMemoryEvent {
                operation: DeviceMemoryOperation::Synchronize,
                allocation: None,
                offset: 0,
                byte_len: 0,
                outcome: DeviceMemoryOutcome::Completed,
                release_kind: None,
            },
        )
    }

    fn release_device_allocation(
        &mut self,
        allocation: &mut Self::Allocation,
    ) -> Result<(), BackendError> {
        match self.validate_allocation_device(allocation) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        if allocation.resource.is_none() {
            return Err(BackendError::AllocationAlreadyReleased {
                device: allocation.device,
            });
        }
        let call = match Self::next_call(&mut self.release_calls, DeviceMemoryOperation::Release) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        if let Some(error) = self.fire_fault(
            self.faults.release,
            call,
            DeviceMemoryOperation::Release,
            Some(allocation.serial),
            allocation.byte_len,
        ) {
            // The resource is deliberately left live so exactly one Drop
            // fallback remains owed.
            return Err(error);
        }
        match allocation.resource.take() {
            Some(resource) => drop(resource),
            None => {
                return Err(BackendError::AllocationAlreadyReleased {
                    device: allocation.device,
                });
            }
        }
        record_memory(
            &self.journal,
            DeviceMemoryEvent {
                operation: DeviceMemoryOperation::Release,
                allocation: Some(allocation.serial),
                offset: 0,
                byte_len: allocation.byte_len,
                outcome: DeviceMemoryOutcome::Completed,
                release_kind: Some(ReleaseKind::Explicit),
            },
        )
    }
}

impl ReferenceDeviceMemory {
    /// Both placements are allocated, counted and journalled alike.
    pub(super) fn allocate(
        &mut self,
        byte_len: u64,
        placement: AllocationPlacement,
    ) -> Result<ReferenceAllocation, BackendError> {
        let call = match Self::next_call(&mut self.allocate_calls, DeviceMemoryOperation::Allocate)
        {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        if let Some(error) = self.fire_fault(
            self.faults.allocate,
            call,
            DeviceMemoryOperation::Allocate,
            None,
            byte_len,
        ) {
            return Err(error);
        }
        let length = match device_length_to_usize(byte_len) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let mut bytes = Vec::new();
        if let Err(source) = bytes.try_reserve_exact(length) {
            return Err(BackendError::HostBufferAllocationFailed { byte_len, source });
        }
        bytes.resize(length, 0);
        let serial = match self.next_serial.checked_add(1) {
            Some(value) => value,
            None => {
                return Err(BackendError::ReferenceCallCounterOverflow {
                    operation: DeviceMemoryOperation::Allocate,
                });
            }
        };
        self.next_serial = serial;
        let serial = AllocationSerial(serial);
        match record_memory(
            &self.journal,
            DeviceMemoryEvent {
                operation: DeviceMemoryOperation::Allocate,
                allocation: Some(serial),
                offset: 0,
                byte_len,
                outcome: DeviceMemoryOutcome::Completed,
                release_kind: None,
            },
        ) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        Ok(ReferenceAllocation {
            serial,
            device: self.device.id(),
            byte_len,
            placement,
            resource: Some(bytes.into_boxed_slice()),
            journal: Rc::clone(&self.journal),
        })
    }
}

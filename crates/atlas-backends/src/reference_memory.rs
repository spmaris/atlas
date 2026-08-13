use std::{cell::RefCell, rc::Rc};

use crate::{
    BackendError, BackendKind, DeviceAllocation, DeviceId, DeviceInfo, DeviceKind,
    DeviceMemoryBackend, DeviceMemoryOperation,
    device_memory::{checked_span_end, device_length_to_usize},
};

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct AllocationSerial(u64);

impl AllocationSerial {
    #[must_use]
    pub const fn value(self) -> u64 {
        self.0
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DeviceMemoryOutcome {
    Completed,
    Failed,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReleaseKind {
    Explicit,
    DropFallback,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DeviceMemoryEvent {
    operation: DeviceMemoryOperation,
    allocation: Option<AllocationSerial>,
    offset: u64,
    byte_len: u64,
    outcome: DeviceMemoryOutcome,
    release_kind: Option<ReleaseKind>,
}

impl DeviceMemoryEvent {
    #[must_use]
    pub const fn operation(&self) -> DeviceMemoryOperation {
        self.operation
    }
    #[must_use]
    pub const fn allocation(&self) -> Option<AllocationSerial> {
        self.allocation
    }
    #[must_use]
    pub const fn offset(&self) -> u64 {
        self.offset
    }
    #[must_use]
    pub const fn byte_len(&self) -> u64 {
        self.byte_len
    }
    #[must_use]
    pub const fn outcome(&self) -> DeviceMemoryOutcome {
        self.outcome
    }
    #[must_use]
    pub const fn release_kind(&self) -> Option<ReleaseKind> {
        self.release_kind
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ReferenceFaultPlan {
    allocate: Option<u64>,
    populate: Option<u64>,
    synchronize: Option<u64>,
    release: Option<u64>,
}

impl ReferenceFaultPlan {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            allocate: None,
            populate: None,
            synchronize: None,
            release: None,
        }
    }

    #[must_use]
    pub const fn fail_allocate_on_call(mut self, call: u64) -> Self {
        self.allocate = Some(call);
        self
    }

    #[must_use]
    pub const fn fail_populate_on_call(mut self, call: u64) -> Self {
        self.populate = Some(call);
        self
    }

    #[must_use]
    pub const fn fail_synchronize_on_call(mut self, call: u64) -> Self {
        self.synchronize = Some(call);
        self
    }

    #[must_use]
    pub const fn fail_release_on_call(mut self, call: u64) -> Self {
        self.release = Some(call);
        self
    }
}

struct ReferenceJournal {
    events: Vec<DeviceMemoryEvent>,
}

#[derive(Clone)]
pub struct ReferenceMemoryProbe {
    journal: Rc<RefCell<ReferenceJournal>>,
}

impl ReferenceMemoryProbe {
    pub fn events(&self) -> Result<Vec<DeviceMemoryEvent>, BackendError> {
        match self.journal.try_borrow() {
            Ok(journal) => Ok(journal.events.clone()),
            Err(_) => Err(BackendError::ReferenceJournalUnavailable),
        }
    }

    pub fn operations(&self) -> Result<Vec<DeviceMemoryOperation>, BackendError> {
        match self.journal.try_borrow() {
            Ok(journal) => Ok(journal
                .events
                .iter()
                .map(DeviceMemoryEvent::operation)
                .collect()),
            Err(_) => Err(BackendError::ReferenceJournalUnavailable),
        }
    }
}

fn record(
    journal: &Rc<RefCell<ReferenceJournal>>,
    event: DeviceMemoryEvent,
) -> Result<(), BackendError> {
    match journal.try_borrow_mut() {
        Ok(mut value) => {
            value.events.push(event);
            Ok(())
        }
        Err(_) => Err(BackendError::ReferenceJournalUnavailable),
    }
}

pub struct ReferenceAllocation {
    serial: AllocationSerial,
    device: DeviceId,
    byte_len: u64,
    /// `None` means released. Both the explicit release path and the `Drop`
    /// fallback consume it with `take()`, which structurally prevents a double
    /// release rather than relying on a discipline flag.
    resource: Option<Box<[u8]>>,
    journal: Rc<RefCell<ReferenceJournal>>,
}

impl ReferenceAllocation {
    #[must_use]
    pub const fn serial(&self) -> AllocationSerial {
        self.serial
    }
}

impl DeviceAllocation for ReferenceAllocation {
    fn device_id(&self) -> DeviceId {
        self.device
    }

    fn byte_len(&self) -> u64 {
        self.byte_len
    }

    fn is_released(&self) -> bool {
        self.resource.is_none()
    }
}

impl Drop for ReferenceAllocation {
    fn drop(&mut self) {
        match self.resource.take() {
            None => {}
            Some(resource) => {
                drop(resource);
                let event = DeviceMemoryEvent {
                    operation: DeviceMemoryOperation::Release,
                    allocation: Some(self.serial),
                    offset: 0,
                    byte_len: self.byte_len,
                    outcome: DeviceMemoryOutcome::Completed,
                    release_kind: Some(ReleaseKind::DropFallback),
                };
                match record(&self.journal, event) {
                    Ok(()) => {}
                    Err(error) => atlas_utils::error!(
                        allocation_serial = self.serial.value(),
                        byte_len = self.byte_len,
                        error = %error,
                        "reference device allocation drop fallback could not be recorded"
                    ),
                }
            }
        }
    }
}

pub struct ReferenceDeviceMemory {
    device: DeviceInfo,
    faults: ReferenceFaultPlan,
    journal: Rc<RefCell<ReferenceJournal>>,
    next_serial: u64,
    allocate_calls: u64,
    populate_calls: u64,
    synchronize_calls: u64,
    release_calls: u64,
}

impl ReferenceDeviceMemory {
    #[must_use]
    pub fn new() -> Self {
        Self::with_fault_plan(ReferenceFaultPlan::new())
    }

    #[must_use]
    pub fn with_fault_plan(faults: ReferenceFaultPlan) -> Self {
        Self {
            device: reference_device(),
            faults,
            journal: Rc::new(RefCell::new(ReferenceJournal { events: Vec::new() })),
            next_serial: 0,
            allocate_calls: 0,
            populate_calls: 0,
            synchronize_calls: 0,
            release_calls: 0,
        }
    }

    #[must_use]
    pub fn probe(&self) -> ReferenceMemoryProbe {
        ReferenceMemoryProbe {
            journal: Rc::clone(&self.journal),
        }
    }

    pub fn read_allocation_bytes(
        &self,
        allocation: &ReferenceAllocation,
        offset: u64,
        length: u64,
    ) -> Result<Vec<u8>, BackendError> {
        match self.validate_allocation_device(allocation) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        let resource = match allocation.resource.as_ref() {
            Some(value) => value,
            None => {
                return Err(BackendError::AllocationAlreadyReleased {
                    device: allocation.device,
                });
            }
        };
        let end = match checked_span_end(offset, length, allocation.byte_len) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let start_index = match device_length_to_usize(offset) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let end_index = match device_length_to_usize(end) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let bytes = resource[start_index..end_index].to_vec();
        match record(
            &self.journal,
            DeviceMemoryEvent {
                operation: DeviceMemoryOperation::VerificationReadback,
                allocation: Some(allocation.serial),
                offset,
                byte_len: length,
                outcome: DeviceMemoryOutcome::Completed,
                release_kind: None,
            },
        ) {
            Ok(()) => Ok(bytes),
            Err(error) => Err(error),
        }
    }

    fn validate_allocation_device(
        &self,
        allocation: &ReferenceAllocation,
    ) -> Result<(), BackendError> {
        if allocation.device == self.device.id() {
            return Ok(());
        }
        Err(BackendError::AllocationDeviceMismatch {
            expected: self.device.id(),
            actual: allocation.device,
        })
    }

    fn next_call(counter: &mut u64, operation: DeviceMemoryOperation) -> Result<u64, BackendError> {
        match counter.checked_add(1) {
            Some(value) => {
                *counter = value;
                Ok(value)
            }
            None => Err(BackendError::ReferenceCallCounterOverflow { operation }),
        }
    }

    fn fire_fault(
        &self,
        configured: Option<u64>,
        call: u64,
        operation: DeviceMemoryOperation,
        allocation: Option<AllocationSerial>,
        byte_len: u64,
    ) -> Option<BackendError> {
        if configured != Some(call) {
            return None;
        }
        match record(
            &self.journal,
            DeviceMemoryEvent {
                operation,
                allocation,
                offset: 0,
                byte_len,
                outcome: DeviceMemoryOutcome::Failed,
                release_kind: None,
            },
        ) {
            Ok(()) => Some(BackendError::ReferenceMemoryFault { operation, call }),
            Err(error) => Some(error),
        }
    }
}

impl Default for ReferenceDeviceMemory {
    fn default() -> Self {
        Self::new()
    }
}

impl DeviceMemoryBackend for ReferenceDeviceMemory {
    type Allocation = ReferenceAllocation;

    fn device(&self) -> &DeviceInfo {
        &self.device
    }

    fn allocate_device_bytes(&mut self, byte_len: u64) -> Result<Self::Allocation, BackendError> {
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
        match record(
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
            resource: Some(bytes.into_boxed_slice()),
            journal: Rc::clone(&self.journal),
        })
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
        record(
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

    fn synchronize_device_transfers(&mut self) -> Result<(), BackendError> {
        let call = match Self::next_call(
            &mut self.synchronize_calls,
            DeviceMemoryOperation::Synchronize,
        ) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        if let Some(error) = self.fire_fault(
            self.faults.synchronize,
            call,
            DeviceMemoryOperation::Synchronize,
            None,
            0,
        ) {
            return Err(error);
        }
        record(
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
        record(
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

fn reference_device() -> DeviceInfo {
    DeviceInfo::new(
        DeviceId::new(BackendKind::Cpu, 0),
        "Atlas reference host-backed device memory".to_owned(),
        None,
        0,
        DeviceKind::Cpu,
    )
}

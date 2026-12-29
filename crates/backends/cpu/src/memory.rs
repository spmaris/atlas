use std::{cell::RefCell, rc::Rc};

use atlas_backend::implementer::{
    device_memory::{checked_span_end, device_length_to_usize},
    embedding::validate_embedding_geometry,
    numerical, qwen4,
};
use atlas_backend::*;
use atlas_core::{LinearArithmetic, StoredDType, Summation, TokenId};

/// Columns summed sequentially before a block partial joins the row total. The
/// HIP kernel and the independent oracle use the same blocked order.
const LINEAR_ACCUMULATION_BLOCK: usize = 128;

mod async_readback;
mod device_memory_backend;
mod host_copy;
mod host_rows;
mod journal;
mod linear_embedding;
mod numerical_execution;
mod routing_readback;
mod stored_row;

pub use journal::{
    AllocationSerial, DeviceMemoryEvent, DeviceMemoryOutcome, ReferenceEvent, ReferenceFaultPlan,
    ReferenceMemoryProbe, ReferenceOperation, ReleaseKind,
};
use journal::{ReferenceJournal, record_execution, record_memory};

pub struct ReferenceAllocation {
    serial: AllocationSerial,
    device: DeviceId,
    byte_len: u64,
    /// Ordinary memory in either case; the placement decides which operations
    /// take it.
    placement: AllocationPlacement,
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

    /// Refuses pinned host rows, for operations that take device allocations alone.
    fn require_device(&self) -> Result<(), BackendError> {
        match self.placement {
            AllocationPlacement::Device => Ok(()),
            AllocationPlacement::PinnedHost => Err(BackendError::HostRowsNotAccepted {
                device: self.device,
            }),
        }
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

    fn placement(&self) -> AllocationPlacement {
        self.placement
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
                match record_memory(&self.journal, event) {
                    Ok(()) => {}
                    Err(error) => tracing::error!(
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
    router_readback_calls: u64,
    numerical_calls: [u64; numerical::NUMERICAL_PRIMITIVE_COUNT],
    device: DeviceInfo,
    faults: ReferenceFaultPlan,
    journal: Rc<RefCell<ReferenceJournal>>,
    next_serial: u64,
    allocate_calls: u64,
    populate_calls: u64,
    copy_to_host_calls: u64,
    wait_calls: u64,
    release_calls: u64,
    execute_embedding_calls: u64,
    execute_linear_calls: u64,
    summation: Summation,
    linear_arithmetic: LinearArithmetic,
    recurrence_arithmetic: atlas_core::RecurrenceArithmetic,
    attention_sums: atlas_core::AttentionSums,
}

impl ReferenceDeviceMemory {
    #[must_use]
    pub fn new() -> Self {
        Self::with_fault_plan(ReferenceFaultPlan::new())
    }

    #[must_use]
    pub fn with_fault_plan(faults: ReferenceFaultPlan) -> Self {
        Self::with_reported_capacity_and_fault_plan(0, faults)
    }

    #[must_use]
    pub fn with_reported_capacity(total_memory: u64) -> Self {
        Self::with_reported_capacity_and_fault_plan(total_memory, ReferenceFaultPlan::new())
    }

    #[must_use]
    pub fn with_reported_capacity_and_fault_plan(
        total_memory: u64,
        faults: ReferenceFaultPlan,
    ) -> Self {
        Self {
            device: reference_device(0, total_memory),
            numerical_calls: [0; numerical::NUMERICAL_PRIMITIVE_COUNT],
            router_readback_calls: 0,
            faults,
            journal: Rc::new(RefCell::new(ReferenceJournal {
                memory_events: Vec::new(),
                timeline: Vec::new(),
            })),
            next_serial: 0,
            allocate_calls: 0,
            populate_calls: 0,
            copy_to_host_calls: 0,
            wait_calls: 0,
            release_calls: 0,
            execute_embedding_calls: 0,
            execute_linear_calls: 0,
            summation: Summation::Sequential,
            linear_arithmetic: LinearArithmetic::Precise,
            recurrence_arithmetic: atlas_core::RecurrenceArithmetic::Ordered,
            attention_sums: atlas_core::AttentionSums::Ordered,
        }
    }

    #[must_use]
    pub fn with_reported_capacity_on_ordinal(ordinal: u32, total_memory: u64) -> Self {
        let mut memory =
            Self::with_reported_capacity_and_fault_plan(total_memory, ReferenceFaultPlan::new());
        memory.device = reference_device(ordinal, total_memory);
        memory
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
        match record_memory(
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
        match record_memory(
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

    fn next_embedding_call(
        counter: &mut u64,
        operation: EmbeddingExecutionOperation,
    ) -> Result<u64, BackendError> {
        match counter.checked_add(1) {
            Some(value) => {
                *counter = value;
                Ok(value)
            }
            None => Err(BackendError::ReferenceEmbeddingCallCounterOverflow { operation }),
        }
    }

    fn fire_embedding_fault(
        &self,
        configured: Option<u64>,
        call: u64,
        operation: EmbeddingExecutionOperation,
        event_operation: ReferenceOperation,
        allocation: Option<AllocationSerial>,
        byte_len: u64,
    ) -> Option<BackendError> {
        if configured != Some(call) {
            return None;
        }
        match record_execution(
            &self.journal,
            ReferenceEvent {
                operation: event_operation,
                allocation,
                offset: 0,
                byte_len,
                outcome: DeviceMemoryOutcome::Failed,
                release_kind: None,
            },
        ) {
            Ok(()) => Some(BackendError::ReferenceEmbeddingFault { operation, call }),
            Err(error) => Some(error),
        }
    }
}

impl ReferenceDeviceMemory {
    fn linear_event(
        &self,
        serial: Option<AllocationSerial>,
        bytes: u64,
        failed: bool,
    ) -> Result<(), BackendError> {
        record_execution(
            &self.journal,
            ReferenceEvent {
                operation: ReferenceOperation::ExecuteLinear,
                allocation: serial,
                offset: 0,
                byte_len: bytes,
                outcome: if failed {
                    DeviceMemoryOutcome::Failed
                } else {
                    DeviceMemoryOutcome::Completed
                },
                release_kind: None,
            },
        )
    }
}

impl Default for ReferenceDeviceMemory {
    fn default() -> Self {
        Self::new()
    }
}

fn reference_device(ordinal: u32, total_memory: u64) -> DeviceInfo {
    DeviceInfo::new(
        DeviceId::new(crate::CPU_BACKEND, ordinal),
        "Atlas reference host-backed device memory".to_owned(),
        None,
        total_memory,
        DeviceKind::Cpu,
    )
}

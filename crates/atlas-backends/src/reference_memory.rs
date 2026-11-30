use std::{cell::RefCell, rc::Rc};

use crate::{
    BackendError, BackendKind, DeviceAllocation, DeviceAllocationView, DeviceAllocationViewMut,
    DeviceId, DeviceInfo, DeviceKind, DeviceMemoryBackend, DeviceMemoryOperation,
    EmbeddingExecutionBackend, EmbeddingExecutionOperation,
    device_memory::{checked_span_end, device_length_to_usize},
    embedding::validate_embedding_geometry,
};
use atlas_core::{StoredDType, TokenId};

/// Columns summed sequentially before a block partial joins the row total. The
/// HIP kernel and the independent oracle use the same blocked order.
const LINEAR_ACCUMULATION_BLOCK: usize = 128;

#[path = "reference_numerical.rs"]
mod numerical_execution;
#[path = "reference_routing.rs"]
mod routing_readback;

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
pub enum ReferenceOperation {
    RouterReadback(crate::RouterReadbackOperation),
    Numerical {
        primitive: crate::NumericalPrimitive,
        operation: crate::NumericalExecutionOperation,
    },
    Memory(DeviceMemoryOperation),
    ExecuteEmbedding,
    SynchronizeEmbedding,
    ExecuteLinear,
    SynchronizeLinear,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ReferenceEvent {
    operation: ReferenceOperation,
    allocation: Option<AllocationSerial>,
    offset: u64,
    byte_len: u64,
    outcome: DeviceMemoryOutcome,
    release_kind: Option<ReleaseKind>,
}

impl ReferenceEvent {
    #[must_use]
    pub const fn operation(&self) -> ReferenceOperation {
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
    router_readback: [Option<u64>; 2],
    numerical: [[Option<u64>; 2]; crate::numerical::NUMERICAL_PRIMITIVE_COUNT],
    allocate: Option<u64>,
    populate: Option<u64>,
    synchronize: Option<u64>,
    release: Option<u64>,
    execute_embedding: Option<u64>,
    synchronize_embedding: Option<u64>,
    execute_linear: Option<u64>,
    synchronize_linear: Option<u64>,
}

impl ReferenceFaultPlan {
    #[must_use]
    pub const fn fail_router_readback_on_call(mut self, call: u64) -> Self {
        self.router_readback[0] = Some(call);
        self
    }
    #[must_use]
    pub const fn fail_synchronize_router_readback_on_call(mut self, call: u64) -> Self {
        self.router_readback[1] = Some(call);
        self
    }
    #[must_use]
    pub const fn fail_numerical_on_call(
        mut self,
        primitive: crate::NumericalPrimitive,
        operation: crate::NumericalExecutionOperation,
        call: u64,
    ) -> Self {
        self.numerical[primitive.index()][operation.index()] = Some(call);
        self
    }
    #[must_use]
    pub const fn fail_execute_linear_on_call(mut self, call: u64) -> Self {
        self.execute_linear = Some(call);
        self
    }
    #[must_use]
    pub const fn fail_synchronize_linear_on_call(mut self, call: u64) -> Self {
        self.synchronize_linear = Some(call);
        self
    }
    #[must_use]
    pub const fn new() -> Self {
        Self {
            numerical: [[None; 2]; crate::numerical::NUMERICAL_PRIMITIVE_COUNT],
            router_readback: [None; 2],
            allocate: None,
            populate: None,
            synchronize: None,
            release: None,
            execute_embedding: None,
            synchronize_embedding: None,
            execute_linear: None,
            synchronize_linear: None,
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

    #[must_use]
    pub const fn fail_execute_embedding_on_call(mut self, call: u64) -> Self {
        self.execute_embedding = Some(call);
        self
    }

    #[must_use]
    pub const fn fail_synchronize_embedding_on_call(mut self, call: u64) -> Self {
        self.synchronize_embedding = Some(call);
        self
    }
}

struct ReferenceJournal {
    memory_events: Vec<DeviceMemoryEvent>,
    timeline: Vec<ReferenceEvent>,
}

#[derive(Clone)]
pub struct ReferenceMemoryProbe {
    journal: Rc<RefCell<ReferenceJournal>>,
}

impl ReferenceMemoryProbe {
    pub fn events(&self) -> Result<Vec<DeviceMemoryEvent>, BackendError> {
        match self.journal.try_borrow() {
            Ok(journal) => Ok(journal.memory_events.clone()),
            Err(_) => Err(BackendError::ReferenceJournalUnavailable),
        }
    }

    pub fn operations(&self) -> Result<Vec<DeviceMemoryOperation>, BackendError> {
        match self.journal.try_borrow() {
            Ok(journal) => Ok(journal
                .memory_events
                .iter()
                .map(DeviceMemoryEvent::operation)
                .collect()),
            Err(_) => Err(BackendError::ReferenceJournalUnavailable),
        }
    }

    pub fn timeline(&self) -> Result<Vec<ReferenceEvent>, BackendError> {
        match self.journal.try_borrow() {
            Ok(journal) => Ok(journal.timeline.clone()),
            Err(_) => Err(BackendError::ReferenceJournalUnavailable),
        }
    }
}

fn record_memory(
    journal: &Rc<RefCell<ReferenceJournal>>,
    event: DeviceMemoryEvent,
) -> Result<(), BackendError> {
    match journal.try_borrow_mut() {
        Ok(mut value) => {
            value.memory_events.push(event);
            value.timeline.push(ReferenceEvent {
                operation: ReferenceOperation::Memory(event.operation),
                allocation: event.allocation,
                offset: event.offset,
                byte_len: event.byte_len,
                outcome: event.outcome,
                release_kind: event.release_kind,
            });
            Ok(())
        }
        Err(_) => Err(BackendError::ReferenceJournalUnavailable),
    }
}

fn record_execution(
    journal: &Rc<RefCell<ReferenceJournal>>,
    event: ReferenceEvent,
) -> Result<(), BackendError> {
    match journal.try_borrow_mut() {
        Ok(mut value) => {
            value.timeline.push(event);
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
                match record_memory(&self.journal, event) {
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
    router_readback_calls: [u64; 2],
    numerical_calls: [[u64; 2]; crate::numerical::NUMERICAL_PRIMITIVE_COUNT],
    device: DeviceInfo,
    faults: ReferenceFaultPlan,
    journal: Rc<RefCell<ReferenceJournal>>,
    next_serial: u64,
    allocate_calls: u64,
    populate_calls: u64,
    synchronize_calls: u64,
    release_calls: u64,
    execute_embedding_calls: u64,
    synchronize_embedding_calls: u64,
    execute_linear_calls: u64,
    synchronize_linear_calls: u64,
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
            numerical_calls: [[0; 2]; crate::numerical::NUMERICAL_PRIMITIVE_COUNT],
            router_readback_calls: [0; 2],
            faults,
            journal: Rc::new(RefCell::new(ReferenceJournal {
                memory_events: Vec::new(),
                timeline: Vec::new(),
            })),
            next_serial: 0,
            allocate_calls: 0,
            populate_calls: 0,
            synchronize_calls: 0,
            release_calls: 0,
            execute_embedding_calls: 0,
            synchronize_embedding_calls: 0,
            execute_linear_calls: 0,
            synchronize_linear_calls: 0,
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
        operation: crate::LinearExecutionOperation,
        serial: Option<AllocationSerial>,
        bytes: u64,
        failed: bool,
    ) -> Result<(), BackendError> {
        record_execution(
            &self.journal,
            ReferenceEvent {
                operation: match operation {
                    crate::LinearExecutionOperation::Execute => ReferenceOperation::ExecuteLinear,
                    crate::LinearExecutionOperation::Synchronize => {
                        ReferenceOperation::SynchronizeLinear
                    }
                },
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

impl crate::LinearExecutionBackend for ReferenceDeviceMemory {
    fn execute_linear_to_f32(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        weights: DeviceAllocationView<'_, Self::Allocation>,
        input_features: u64,
        output_features: u64,
        dtype: StoredDType,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        let geometry = match crate::LinearGeometry::new(input_features, output_features, dtype) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        match geometry.validate_views(self.device.id(), &input, &weights, dtype, &output) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        let n = match device_length_to_usize(input_features) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let m = match device_length_to_usize(output_features) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let ix = match device_length_to_usize(input.offset()) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let wx = match device_length_to_usize(weights.offset()) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let ox = match device_length_to_usize(output.offset()) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let input_data = match input.allocation().resource.as_ref() {
            Some(value) => value,
            None => {
                return Err(BackendError::AllocationAlreadyReleased {
                    device: input.device_id(),
                });
            }
        };
        let weight_data = match weights.allocation().resource.as_ref() {
            Some(value) => value,
            None => {
                return Err(BackendError::AllocationAlreadyReleased {
                    device: weights.device_id(),
                });
            }
        };
        self.execute_linear_calls = match self.execute_linear_calls.checked_add(1) {
            Some(value) => value,
            None => return Err(BackendError::LinearCallCounterOverflow),
        };
        let operation = crate::LinearExecutionOperation::Execute;
        let serial = output.allocation_mut().serial;
        if self.faults.execute_linear == Some(self.execute_linear_calls) {
            match self.linear_event(operation, Some(serial), geometry.output_bytes(), true) {
                Ok(()) => {}
                Err(error) => return Err(error),
            }
            return Err(BackendError::ReferenceLinearFault {
                operation,
                call: self.execute_linear_calls,
            });
        }
        let out_device = output.device_id();
        let out = match output.allocation_mut().resource.as_mut() {
            Some(value) => value,
            None => return Err(BackendError::AllocationAlreadyReleased { device: out_device }),
        };
        let stride = if dtype == StoredDType::Bf16 { 2 } else { 4 };
        for row in 0..m {
            // Blocked accumulation: every 128-column block is summed
            // sequentially from zero and the block partials are then summed in
            // order, exactly as the independent oracle (and the HIP kernel) do.
            let mut sum = 0_f32;
            let mut partial = 0_f32;
            for column in 0..n {
                if column != 0 && column % LINEAR_ACCUMULATION_BLOCK == 0 {
                    sum += partial;
                    partial = 0_f32;
                }
                let i = ix + column * 4;
                let x = f32::from_le_bytes([
                    input_data[i],
                    input_data[i + 1],
                    input_data[i + 2],
                    input_data[i + 3],
                ]);
                let w = wx + (row * n + column) * stride;
                let weight = if stride == 2 {
                    f32::from_bits(
                        u32::from(u16::from_le_bytes([weight_data[w], weight_data[w + 1]])) << 16,
                    )
                } else {
                    f32::from_le_bytes([
                        weight_data[w],
                        weight_data[w + 1],
                        weight_data[w + 2],
                        weight_data[w + 3],
                    ])
                };
                partial += x * weight;
            }
            sum += partial;
            out[ox + row * 4..ox + row * 4 + 4].copy_from_slice(&sum.to_le_bytes());
        }
        self.linear_event(operation, Some(serial), geometry.output_bytes(), false)
    }

    fn synchronize_linear_execution(&mut self) -> Result<(), BackendError> {
        self.synchronize_linear_calls = match self.synchronize_linear_calls.checked_add(1) {
            Some(value) => value,
            None => return Err(BackendError::LinearCallCounterOverflow),
        };
        let operation = crate::LinearExecutionOperation::Synchronize;
        let failed = self.faults.synchronize_linear == Some(self.synchronize_linear_calls);
        match self.linear_event(operation, None, 0, failed) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        if failed {
            Err(BackendError::ReferenceLinearFault {
                operation,
                call: self.synchronize_linear_calls,
            })
        } else {
            Ok(())
        }
    }
}

impl EmbeddingExecutionBackend for ReferenceDeviceMemory {
    fn execute_embedding_to_f32(
        &mut self,
        weights: DeviceAllocationView<'_, Self::Allocation>,
        shape: &[u64],
        stored_dtype: StoredDType,
        token: TokenId,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        let geometry = match validate_embedding_geometry(
            self.device.id(),
            &weights,
            shape,
            stored_dtype,
            token,
            &output,
        ) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let call = match Self::next_embedding_call(
            &mut self.execute_embedding_calls,
            EmbeddingExecutionOperation::Execute,
        ) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        if let Some(error) = self.fire_embedding_fault(
            self.faults.execute_embedding,
            call,
            EmbeddingExecutionOperation::Execute,
            ReferenceOperation::ExecuteEmbedding,
            Some(output.allocation_mut().serial),
            geometry.output_bytes,
        ) {
            return Err(error);
        }
        let input_start = match weights.offset().checked_add(geometry.row_offset) {
            Some(value) => value,
            None => return Err(BackendError::EmbeddingGeometryOverflow),
        };
        let input_end = match input_start.checked_add(geometry.row_bytes) {
            Some(value) => value,
            None => return Err(BackendError::EmbeddingGeometryOverflow),
        };
        let input_start = match device_length_to_usize(input_start) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let input_end = match device_length_to_usize(input_end) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let input_resource = match weights.allocation().resource.as_ref() {
            Some(value) => value,
            None => {
                return Err(BackendError::AllocationAlreadyReleased {
                    device: weights.device_id(),
                });
            }
        };
        let row = &input_resource[input_start..input_end];
        let output_start = match device_length_to_usize(output.offset()) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let output_end_u64 = match output.offset().checked_add(geometry.output_bytes) {
            Some(value) => value,
            None => return Err(BackendError::EmbeddingGeometryOverflow),
        };
        let output_end = match device_length_to_usize(output_end_u64) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let output_offset = output.offset();
        let output_allocation = output.allocation_mut();
        let output_serial = output_allocation.serial;
        let output_resource = match output_allocation.resource.as_mut() {
            Some(value) => value,
            None => {
                return Err(BackendError::AllocationAlreadyReleased {
                    device: output_allocation.device,
                });
            }
        };
        let destination = &mut output_resource[output_start..output_end];
        match stored_dtype {
            StoredDType::F32 => destination.copy_from_slice(row),
            StoredDType::Bf16 => {
                for (source, target) in row.chunks_exact(2).zip(destination.chunks_exact_mut(4)) {
                    let bits = u16::from_le_bytes([source[0], source[1]]);
                    target.copy_from_slice(&f32::from_bits(u32::from(bits) << 16).to_le_bytes());
                }
            }
            _ => return Err(BackendError::UnsupportedEmbeddingDType { stored_dtype }),
        }
        record_execution(
            &self.journal,
            ReferenceEvent {
                operation: ReferenceOperation::ExecuteEmbedding,
                allocation: Some(output_serial),
                offset: output_offset,
                byte_len: geometry.output_bytes,
                outcome: DeviceMemoryOutcome::Completed,
                release_kind: None,
            },
        )
    }

    fn synchronize_embedding_execution(&mut self) -> Result<(), BackendError> {
        let call = match Self::next_embedding_call(
            &mut self.synchronize_embedding_calls,
            EmbeddingExecutionOperation::Synchronize,
        ) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        if let Some(error) = self.fire_embedding_fault(
            self.faults.synchronize_embedding,
            call,
            EmbeddingExecutionOperation::Synchronize,
            ReferenceOperation::SynchronizeEmbedding,
            None,
            0,
        ) {
            return Err(error);
        }
        record_execution(
            &self.journal,
            ReferenceEvent {
                operation: ReferenceOperation::SynchronizeEmbedding,
                allocation: None,
                offset: 0,
                byte_len: 0,
                outcome: DeviceMemoryOutcome::Completed,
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

fn reference_device(ordinal: u32, total_memory: u64) -> DeviceInfo {
    DeviceInfo::new(
        DeviceId::new(BackendKind::Cpu, ordinal),
        "Atlas reference host-backed device memory".to_owned(),
        None,
        total_memory,
        DeviceKind::Cpu,
    )
}

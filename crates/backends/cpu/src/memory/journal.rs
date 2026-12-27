use super::*;

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct AllocationSerial(pub(super) u64);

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
    RouterReadback(RouterReadbackOperation),
    Numerical {
        primitive: NumericalPrimitive,
        operation: NumericalExecutionOperation,
    },
    Memory(DeviceMemoryOperation),
    ExecuteEmbedding,
    ExecuteLinear,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ReferenceEvent {
    pub(super) operation: ReferenceOperation,
    pub(super) allocation: Option<AllocationSerial>,
    pub(super) offset: u64,
    pub(super) byte_len: u64,
    pub(super) outcome: DeviceMemoryOutcome,
    pub(super) release_kind: Option<ReleaseKind>,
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
    pub(super) operation: DeviceMemoryOperation,
    pub(super) allocation: Option<AllocationSerial>,
    pub(super) offset: u64,
    pub(super) byte_len: u64,
    pub(super) outcome: DeviceMemoryOutcome,
    pub(super) release_kind: Option<ReleaseKind>,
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

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ReferenceFaultPlan {
    pub(super) router_readback: Option<u64>,
    pub(super) numerical: [Option<u64>; numerical::NUMERICAL_PRIMITIVE_COUNT],
    pub(super) allocate: Option<u64>,
    pub(super) populate: Option<u64>,
    pub(super) copy_to_host: Option<u64>,
    pub(super) wait: Option<u64>,
    pub(super) release: Option<u64>,
    pub(super) execute_embedding: Option<u64>,
    pub(super) execute_linear: Option<u64>,
}

impl Default for ReferenceFaultPlan {
    fn default() -> Self {
        Self::new()
    }
}

impl ReferenceFaultPlan {
    #[must_use]
    pub const fn fail_router_readback_on_call(mut self, call: u64) -> Self {
        self.router_readback = Some(call);
        self
    }
    #[must_use]
    pub const fn fail_numerical_on_call(
        mut self,
        primitive: NumericalPrimitive,
        call: u64,
    ) -> Self {
        self.numerical[primitive.index()] = Some(call);
        self
    }
    #[must_use]
    pub const fn fail_execute_linear_on_call(mut self, call: u64) -> Self {
        self.execute_linear = Some(call);
        self
    }
    #[must_use]
    pub const fn new() -> Self {
        Self {
            numerical: [None; numerical::NUMERICAL_PRIMITIVE_COUNT],
            router_readback: None,
            allocate: None,
            populate: None,
            copy_to_host: None,
            wait: None,
            release: None,
            execute_embedding: None,
            execute_linear: None,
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
    pub const fn fail_copy_to_host_on_call(mut self, call: u64) -> Self {
        self.copy_to_host = Some(call);
        self
    }

    #[must_use]
    pub const fn fail_wait_on_call(mut self, call: u64) -> Self {
        self.wait = Some(call);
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
}

pub(super) struct ReferenceJournal {
    pub(super) memory_events: Vec<DeviceMemoryEvent>,
    pub(super) timeline: Vec<ReferenceEvent>,
}

#[derive(Clone)]
pub struct ReferenceMemoryProbe {
    pub(super) journal: Rc<RefCell<ReferenceJournal>>,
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

pub(super) fn record_memory(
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

pub(super) fn record_execution(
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

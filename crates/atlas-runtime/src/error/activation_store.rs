use super::*;

#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum ActivationStoreError {
    #[error("a zero-byte activation cannot be reserved")]
    ZeroByteActivation,
    #[error(
        "activation capacity {capacity} cannot reserve {requested} bytes with {resident} resident, {reserved} reserved and {quarantined} quarantined"
    )]
    CapacityExceeded {
        requested: u64,
        resident: u64,
        reserved: u64,
        quarantined: u64,
        capacity: u64,
    },
    #[error("activation byte accounting overflowed")]
    AccountingOverflow,
    #[error("activation identity allocation overflowed")]
    IdentityOverflow,
    #[error("activation reservation {active:?} is already active")]
    ReservationInProgress { active: ActivationId },
    #[error("activation {id:?} has no active reservation")]
    MissingReservation { id: ActivationId },
    #[error("activation reservation belongs to {active:?}, not {requested:?}")]
    ReservationMismatch {
        requested: ActivationId,
        active: ActivationId,
    },
    #[error("staged activation {staged:?} does not match requested {requested:?}")]
    StagedIdentityMismatch {
        requested: ActivationId,
        staged: ActivationId,
    },
    #[error("activation logical dtype must be F32, received {actual:?}")]
    LogicalDTypeMismatch { actual: StoredDType },
    #[error("activation logical shape must be [rows, width] with rows >= 1, received {actual:?}")]
    ShapeMismatch { actual: Vec<u64> },
    #[error("activation logical shape byte arithmetic overflowed")]
    ShapeByteOverflow,
    #[error("activation owns {actual} logical bytes instead of {expected}")]
    LogicalByteMismatch { expected: u64, actual: u64 },
    #[error("activation belongs to {actual:?}, not store device {expected:?}")]
    DeviceMismatch {
        expected: DeviceId,
        actual: DeviceId,
    },
    #[error("activation allocation {index} was released")]
    AllocationReleased { index: usize },
    #[error("activation allocation {index} belongs to {actual:?}, not {expected:?}")]
    AllocationDeviceMismatch {
        index: usize,
        expected: DeviceId,
        actual: DeviceId,
    },
    #[error("activation allocation {index} owns {actual} bytes instead of {expected}")]
    AllocationByteMismatch {
        index: usize,
        expected: u64,
        actual: u64,
    },
    #[error("activation reservation holds {reserved} bytes but staging owns {staged}")]
    ReservationByteMismatch { reserved: u64, staged: u64 },
    #[error("activation span names missing allocation {index}")]
    MissingAllocation { index: usize },
    #[error("activation span has {actual} bytes instead of {expected}")]
    SpanLengthMismatch { expected: u64, actual: u64 },
    #[error("activation span arithmetic overflowed")]
    SpanOverflow,
    #[error("activation span {offset}..+{length} exceeds allocation of {allocation_bytes} bytes")]
    SpanOutOfBounds {
        offset: u64,
        length: u64,
        allocation_bytes: u64,
    },
    #[error("activation {id:?} is not resident")]
    UnknownActivation { id: ActivationId },
    #[error("removing activation {id:?} underflowed resident accounting")]
    ResidentAccountingUnderflow { id: ActivationId },
    #[error("activation quarantine accounting overflowed")]
    QuarantineOverflow,
}

/// This is separate from `ActivationStoreError` (which is `Clone + Eq` and
/// cannot own a `BackendError`) so the backend failure keeps its `#[source]`
/// without changing any existing error type.
#[derive(Debug, Error)]
pub enum ActivationRowsViewError {
    #[error("activation {id:?} is not resident")]
    UnknownActivation { id: ActivationId },
    #[error("activation logical dtype must be F32, received {actual:?}")]
    LogicalDType { actual: StoredDType },
    #[error(
        "activation logical shape must be [rows, width] with rows and width >= 1, received {actual:?}"
    )]
    Shape { actual: Vec<u64> },
    #[error("activation logical shape byte arithmetic overflowed")]
    ShapeByteOverflow,
    #[error("activation owns {actual} logical bytes instead of {expected}")]
    LogicalByteMismatch { expected: u64, actual: u64 },
    #[error("activation span has {actual} bytes instead of {expected}")]
    SpanLengthMismatch { expected: u64, actual: u64 },
    #[error("activation span names missing allocation {index}")]
    MissingAllocation { index: usize },
    #[error("activation allocation owns {actual} bytes instead of {expected}")]
    AllocationByteMismatch { expected: u64, actual: u64 },
    #[error("activation belongs to {actual:?}, not store device {expected:?}")]
    DeviceMismatch {
        expected: DeviceId,
        actual: DeviceId,
    },
    #[error("activation view belongs to {actual:?}, not store device {expected:?}")]
    ViewDeviceMismatch {
        expected: DeviceId,
        actual: DeviceId,
    },
    #[error("activation span offset {offset} is not 4-byte aligned")]
    MisalignedOffset { offset: u64 },
    #[error("activation span cannot be borrowed as a device view")]
    View(#[source] BackendError),
}

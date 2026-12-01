use super::*;

#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum DeviceStoreError {
    #[error(
        "device capacity {capacity} cannot reserve {requested} bytes for {group:?} with {resident} resident, {reserved} reserved and {quarantined} quarantined"
    )]
    CapacityExceeded {
        group: WeightGroupId,
        requested: u64,
        resident: u64,
        reserved: u64,
        quarantined: u64,
        capacity: u64,
    },
    #[error("quarantining {requested} bytes overflowed the {quarantined} already withheld")]
    QuarantineOverflow { quarantined: u64, requested: u64 },
    #[error(
        "device byte accounting overflowed for {group:?}: resident {resident}, requested {requested}"
    )]
    AccountingOverflow {
        group: WeightGroupId,
        resident: u64,
        requested: u64,
    },
    #[error("device group {group:?} is already resident")]
    GroupAlreadyResident { group: WeightGroupId },
    #[error(
        "cannot reserve device group {requested_group:?} while reservation for {active_group:?} is active"
    )]
    ReservationInProgress {
        requested_group: WeightGroupId,
        active_group: WeightGroupId,
    },
    #[error("device group {group:?} has no active reservation")]
    MissingReservation { group: WeightGroupId },
    #[error(
        "device reservation belongs to {active_group:?}, not requested group {requested_group:?}"
    )]
    ReservationGroupMismatch {
        requested_group: WeightGroupId,
        active_group: WeightGroupId,
    },
    #[error(
        "device reservation for {group:?} holds {reserved} bytes but staging allocated {staged}"
    )]
    ReservationByteMismatch {
        group: WeightGroupId,
        reserved: u64,
        staged: u64,
    },
    #[error("staged group {staged_group:?} does not match requested group {requested_group:?}")]
    StagedGroupMismatch {
        requested_group: WeightGroupId,
        staged_group: WeightGroupId,
    },
    #[error("device group {group:?} staged no allocations")]
    GroupHasNoAllocations { group: WeightGroupId },
    #[error("device group {group:?} allocation {index} was already released")]
    AllocationReleased { group: WeightGroupId, index: usize },
    #[error(
        "device group {group:?} allocation {index} owns {actual} bytes instead of the requested {expected}"
    )]
    AllocationByteMismatch {
        group: WeightGroupId,
        index: usize,
        expected: u64,
        actual: u64,
    },
    #[error("device group {group:?} allocation {index} belongs to {actual:?}, not {expected:?}")]
    AllocationDeviceMismatch {
        group: WeightGroupId,
        index: usize,
        expected: DeviceId,
        actual: DeviceId,
    },
    #[error("device group {group:?} tensor {tensor:?} belongs to {actual:?}, not {expected:?}")]
    TensorDeviceMismatch {
        group: WeightGroupId,
        tensor: TensorId,
        expected: DeviceId,
        actual: DeviceId,
    },
    #[error("device group {group:?} contains duplicate tensor {tensor:?}")]
    DuplicateTensor {
        group: WeightGroupId,
        tensor: TensorId,
    },
    #[error(
        "device group {group:?} tensor {tensor:?} names allocation {allocation_index}, which was not staged"
    )]
    MissingAllocation {
        group: WeightGroupId,
        tensor: TensorId,
        allocation_index: usize,
    },
    #[error(
        "device group {group:?} tensor {tensor:?} spans {actual} bytes but is {expected} bytes long"
    )]
    SpanLengthMismatch {
        group: WeightGroupId,
        tensor: TensorId,
        expected: u64,
        actual: u64,
    },
    #[error("device group {group:?} tensor {tensor:?} span {offset}..+{length} overflowed")]
    SpanOverflow {
        group: WeightGroupId,
        tensor: TensorId,
        offset: u64,
        length: u64,
    },
    #[error(
        "device group {group:?} tensors {first:?} and {second:?} overlap inside allocation {allocation_index}"
    )]
    OverlappingSpans {
        group: WeightGroupId,
        allocation_index: usize,
        first: TensorId,
        second: TensorId,
    },
    #[error(
        "device group {group:?} tensor {tensor:?} span {offset}..+{length} exceeds its {allocation_bytes} byte allocation"
    )]
    SpanOutOfBounds {
        group: WeightGroupId,
        tensor: TensorId,
        offset: u64,
        length: u64,
        allocation_bytes: u64,
    },
    #[error(
        "device group {group:?} membership is incomplete: expected {expected} tensors, found {actual}"
    )]
    MembershipMismatch {
        group: WeightGroupId,
        expected: usize,
        actual: usize,
    },
    #[error(
        "device group {group:?} owns {actual} tensor bytes instead of the expected complete {expected}"
    )]
    TensorByteMismatch {
        group: WeightGroupId,
        expected: u64,
        actual: u64,
    },
    #[error("device group {group:?} byte total overflowed")]
    GroupByteOverflow { group: WeightGroupId },
    #[error("device group {group:?} has no owned allocations")]
    MissingGroup { group: WeightGroupId },
    #[error(
        "removing {removed} bytes for device group {group:?} underflowed resident accounting {resident}"
    )]
    ResidentAccountingUnderflow {
        group: WeightGroupId,
        resident: u64,
        removed: u64,
    },
}

use atlas_core::{StoredDType, TensorId, WeightGroupId};
use thiserror::Error;

use crate::{ResidencyState, ResidencyTier, ResidencyTransition, SchedulerAction, TierState};

#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum ResidencyError {
    #[error("unknown weight group {group:?}")]
    UnknownGroup { group: WeightGroupId },
    #[error("transition {transition:?} is illegal from {state:?} for {group:?}")]
    IllegalTransition {
        group: WeightGroupId,
        state: ResidencyState,
        transition: ResidencyTransition,
    },
}

#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum SchedulerError {
    #[error("operation index {operation_index} does not exist")]
    UnknownOperation { operation_index: usize },
    #[error("operation {operation} references unknown residency group {group:?}")]
    UnknownWeightGroup {
        operation: usize,
        group: WeightGroupId,
    },
    #[error("operation {operation} requires an explicit routing decision")]
    MissingRoutingDecision { operation: usize },
    #[error("operation {operation} does not accept a routing decision")]
    UnexpectedRoutingDecision { operation: usize },
    #[error("operation {operation} selected {selected} routed groups, exceeding {max_active}")]
    TooManyRoutedGroups {
        operation: usize,
        selected: usize,
        max_active: usize,
    },
    #[error("weight group {group:?} is not a routed candidate for operation {operation}")]
    GroupNotRoutedCandidate {
        operation: usize,
        group: WeightGroupId,
    },
    #[error("weight group {group:?} is repeated in routing decision for operation {operation}")]
    DuplicateRoutedGroup {
        operation: usize,
        group: WeightGroupId,
    },
    #[error("operation {operation} cannot prepare {group:?}: {tier:?} tier is {state:?}")]
    TierNotReady {
        operation: usize,
        group: WeightGroupId,
        tier: ResidencyTier,
        state: TierState,
    },
}

#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum HostStoreError {
    #[error(
        "host capacity {capacity} cannot reserve {requested} bytes for {group:?} with {resident} resident and {reserved} reserved"
    )]
    CapacityExceeded {
        group: WeightGroupId,
        requested: u64,
        resident: u64,
        reserved: u64,
        capacity: u64,
    },
    #[error(
        "host byte accounting overflowed for {group:?}: resident {resident}, requested {requested}"
    )]
    AccountingOverflow {
        group: WeightGroupId,
        resident: u64,
        requested: u64,
    },
    #[error("host group {group:?} is already resident")]
    GroupAlreadyResident { group: WeightGroupId },
    #[error(
        "cannot reserve host group {requested_group:?} while reservation for {active_group:?} is active"
    )]
    ReservationInProgress {
        requested_group: WeightGroupId,
        active_group: WeightGroupId,
    },
    #[error("host group {group:?} has no active reservation")]
    MissingReservation { group: WeightGroupId },
    #[error(
        "host reservation belongs to {active_group:?}, not requested group {requested_group:?}"
    )]
    ReservationGroupMismatch {
        requested_group: WeightGroupId,
        active_group: WeightGroupId,
    },
    #[error(
        "host reservation for {group:?} contains {reserved} bytes instead of expected {expected}"
    )]
    ReservationByteMismatch {
        group: WeightGroupId,
        reserved: u64,
        expected: u64,
    },
    #[error("host group {group:?} contains duplicate tensor {tensor:?}")]
    DuplicateTensor {
        group: WeightGroupId,
        tensor: TensorId,
    },
    #[error(
        "host group {group:?} membership is incomplete: expected {expected} tensors, found {actual}"
    )]
    MembershipMismatch {
        group: WeightGroupId,
        expected: usize,
        actual: usize,
    },
    #[error(
        "host group {group:?} owns {actual} bytes instead of the expected complete {expected} bytes"
    )]
    GroupByteMismatch {
        group: WeightGroupId,
        expected: u64,
        actual: u64,
    },
    #[error("host group {group:?} byte total overflowed")]
    GroupByteOverflow { group: WeightGroupId },
    #[error("host group {group:?} has no owned buffers")]
    MissingGroup { group: WeightGroupId },
    #[error(
        "removing {removed} bytes for host group {group:?} underflowed resident accounting {resident}"
    )]
    ResidentAccountingUnderflow {
        group: WeightGroupId,
        resident: u64,
        removed: u64,
    },
}

#[derive(Debug, Error)]
pub enum RuntimeError {
    #[error("plan tensor {tensor:?} named {name} does not resolve in checkpoint index")]
    UnresolvedTensor { tensor: TensorId, name: String },
    #[error(
        "plan tensor {tensor:?} dtype {plan_dtype:?} does not match checkpoint dtype {checkpoint_dtype:?}"
    )]
    TensorDTypeMismatch {
        tensor: TensorId,
        plan_dtype: StoredDType,
        checkpoint_dtype: StoredDType,
    },
    #[error("plan tensor {tensor:?} shape does not match checkpoint shape")]
    TensorShapeMismatch {
        tensor: TensorId,
        plan_shape: Vec<u64>,
        checkpoint_shape: Vec<u64>,
    },
    #[error("schedule action construction failed")]
    Scheduler(#[source] SchedulerError),
    #[error("residency transition failed")]
    Residency(#[source] ResidencyError),
    #[error("weight group {group:?} is not present in the model plan")]
    UnknownWeightGroup { group: WeightGroupId },
    #[error("weight group {group:?} references missing plan tensor {tensor:?}")]
    MissingPlanTensor {
        group: WeightGroupId,
        tensor: TensorId,
    },
    #[error("weight group {group:?} repeats plan tensor {tensor:?}")]
    DuplicateGroupTensor {
        group: WeightGroupId,
        tensor: TensorId,
    },
    #[error("stored byte length arithmetic overflowed for tensor {tensor:?}")]
    StoredByteLengthOverflow { tensor: TensorId },
    #[error("stored byte total overflowed for weight group {group:?}")]
    HostGroupByteLengthOverflow { group: WeightGroupId },
    #[error("host staging descriptor for weight group {group:?} was constructed more than once")]
    DuplicateHostGroupDescriptor { group: WeightGroupId },
    #[error("checkpoint payload staging failed for tensor {tensor:?} in weight group {group:?}")]
    Checkpoint {
        group: WeightGroupId,
        tensor: TensorId,
        #[source]
        source: atlas_checkpoint::CheckpointError,
    },
    #[error("host store operation failed for weight group {group:?}")]
    HostStore {
        group: WeightGroupId,
        #[source]
        source: HostStoreError,
    },
    #[error("host group {group:?} needs {required} bytes but only {available} bytes are available")]
    InsufficientHostCapacity {
        group: WeightGroupId,
        required: u64,
        available: u64,
    },
    #[error(
        "host residency/store invariant failed for {group:?}: state {host:?}, buffers present {store_present}"
    )]
    HostStoreResidencyMismatch {
        group: WeightGroupId,
        host: TierState,
        store_present: bool,
    },
    #[error("host store contents disagree with residency state {host:?} for {group:?}")]
    HostStoreContentsMismatch {
        group: WeightGroupId,
        host: TierState,
        #[source]
        source: HostStoreError,
    },
    #[error("host residency state {host:?} cannot execute EnsureHost for {group:?}")]
    HostStateNotReady {
        group: WeightGroupId,
        host: TierState,
    },
    #[error(
        "host recovery invariant failed for {group:?}: buffers present {store_present}, reservation {reservation_group:?}"
    )]
    HostRecoveryStoreMismatch {
        group: WeightGroupId,
        store_present: bool,
        reservation_group: Option<WeightGroupId>,
    },
    #[error("scheduler action {action:?} is unsupported in the host-staging milestone")]
    UnsupportedAction { action: SchedulerAction },
    #[error("host load cleanup failed for {group:?} after {primary}")]
    HostLoadStoreCleanup {
        group: WeightGroupId,
        primary: Box<RuntimeError>,
        #[source]
        cleanup: HostStoreError,
    },
    #[error("host load failure transition failed for {group:?} after {primary}")]
    HostLoadResidencyCleanup {
        group: WeightGroupId,
        primary: Box<RuntimeError>,
        #[source]
        cleanup: ResidencyError,
    },
    #[error("host eviction failure transition failed for {group:?} after {primary}")]
    HostEvictionResidencyCleanup {
        group: WeightGroupId,
        primary: Box<RuntimeError>,
        #[source]
        cleanup: ResidencyError,
    },
}

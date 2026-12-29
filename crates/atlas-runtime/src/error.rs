use atlas_backend::{BackendError, DeviceId};
use atlas_core::{ActivationId, KvCacheId, OperationKind, StoredDType, TensorId, WeightGroupId};
use thiserror::Error;

use crate::{OperationInput, ResidencyState, ResidencyTier, ResidencyTransition, TierState};
mod activation_store;
mod deferred_synchronize;
mod device_store;
mod draft_vocabulary;
mod engram;
mod generation;
mod host_attention;
mod invalid_group_member;
mod kv_attention;
mod kv_cache_store;
mod parallel_summation;
mod parking;
mod qwen4_state;
mod runtime;
pub use self::activation_store::{ActivationRowsViewError, ActivationStoreError};
pub use self::deferred_synchronize::DeferredSynchronizeFailure;
pub use self::device_store::DeviceStoreError;
pub use self::draft_vocabulary::DraftVocabularyError;
pub use self::engram::EngramError;
pub use self::generation::GenerationError;
pub use self::host_attention::HostAttentionError;
pub use self::invalid_group_member::InvalidGroupMember;
pub use self::kv_attention::KvAttentionError;
pub use self::kv_cache_store::{KvCacheFailure, KvCacheStoreError, KvCacheViewError};
pub use self::parallel_summation::ParallelSummationRequiresPack;
pub use self::parking::ParkingError;
pub use self::qwen4_state::Qwen4StateMismatch;
pub use self::runtime::RuntimeError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LinearContract {
    InputKind,
    GroupCount,
    GroupKind,
    RoutedGroups,
    TensorCount,
    TensorRole,
    TensorRank,
    TensorMetadata,
    ActivationMetadata,
    InputFeatures,
}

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
    #[error("operation {operation} received invalid rank, score or routing weight")]
    InvalidRoutingEvidence {
        operation: usize,
        #[source]
        source: atlas_core::RoutingError,
    },
    #[error("operation index {operation_index} does not exist")]
    UnknownOperation { operation_index: usize },
    #[error("operation {operation} requires explicit execution input")]
    MissingOperationInput { operation: usize },
    #[error("operation {operation} of kind {kind:?} does not accept input {input:?}")]
    InappropriateOperationInput {
        operation: usize,
        kind: OperationKind,
        input: OperationInput,
    },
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

#[derive(Clone, Copy, Debug, Error, Eq, PartialEq)]
pub enum RuntimeDeviceCapacityError {
    #[error(
        "runtime device partitions overflow: {weights} weight bytes + {activations} activation bytes"
    )]
    PartitionSumOverflow { weights: u64, activations: u64 },
    #[error(
        "runtime device partitions overflow: {partitions} existing bytes + {kv_caches} KV-cache bytes"
    )]
    KvCachePartitionSumOverflow { partitions: u64, kv_caches: u64 },
}

/// A cleanup failure never replaces the primary failure: both are preserved so
/// the caller can distinguish "the transfer failed" from "the transfer failed
/// and we could not fully release what it had already created".
#[derive(Debug, Error)]
#[error(
    "release={release:?}, additional_release_failures={additional_release_failures}, store={store:?}, residency={residency:?}"
)]
pub struct DeviceCleanupFailure {
    #[source]
    primary: Box<RuntimeError>,
    release: Option<BackendError>,
    additional_release_failures: usize,
    store: Option<DeviceStoreError>,
    residency: Option<ResidencyError>,
}

impl DeviceCleanupFailure {
    pub(crate) const fn new(
        primary: Box<RuntimeError>,
        release: Option<BackendError>,
        additional_release_failures: usize,
        store: Option<DeviceStoreError>,
        residency: Option<ResidencyError>,
    ) -> Self {
        Self {
            primary,
            release,
            additional_release_failures,
            store,
            residency,
        }
    }

    #[must_use]
    pub fn primary(&self) -> &RuntimeError {
        &self.primary
    }

    #[must_use]
    pub const fn release(&self) -> Option<&BackendError> {
        self.release.as_ref()
    }

    #[must_use]
    pub const fn additional_release_failures(&self) -> usize {
        self.additional_release_failures
    }

    #[must_use]
    pub const fn store(&self) -> Option<&DeviceStoreError> {
        self.store.as_ref()
    }

    #[must_use]
    pub const fn residency(&self) -> Option<&ResidencyError> {
        self.residency.as_ref()
    }
}

#[cfg(test)]
mod tests;

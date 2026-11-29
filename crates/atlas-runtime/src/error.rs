use atlas_backends::{BackendError, DeviceId};
use atlas_core::{ActivationId, OperationKind, StoredDType, TensorId, WeightGroupId};
use thiserror::Error;

use crate::{OperationInput, ResidencyState, ResidencyTier, ResidencyTransition, TierState};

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

#[derive(Clone, Copy, Debug, Error, Eq, PartialEq)]
pub enum RuntimeDeviceCapacityError {
    #[error(
        "runtime device partitions overflow: {weights} weight bytes + {activations} activation bytes"
    )]
    PartitionSumOverflow { weights: u64, activations: u64 },
}

#[derive(Debug, Error)]
pub enum RuntimeError {
    #[error("the plan declares an invalid residual stream topology")]
    StreamTopology {
        #[source]
        source: atlas_core::PlanError,
    },
    #[error("stream operation {operation} requires the hyper-connection execution boundary")]
    StreamExecutionBackendRequired { operation: usize },
    #[error("stream operation {operation} violates its numerical, weight or input contract")]
    StreamContract { operation: usize },
    #[error("stream operation {operation} backend failed during {phase:?}")]
    StreamBackend {
        operation: usize,
        phase: atlas_backends::NumericalExecutionOperation,
        #[source]
        source: BackendError,
    },
    #[error("the runtime cannot execute declared quantized-input policy {policy:?}")]
    UnsupportedQuantizedInputPolicy {
        policy: atlas_core::QuantizedInputPolicy,
    },
    #[error("residual operation {operation} requires the explicit residual execution boundary")]
    ResidualExecutionBackendRequired { operation: usize },
    #[error("residual operation {operation} violates its numerical or input contract")]
    ResidualContract { operation: usize },
    #[error("residual operation {operation} backend failed during {phase:?}")]
    ResidualBackend {
        operation: usize,
        phase: atlas_backends::NumericalExecutionOperation,
        #[source]
        source: BackendError,
    },
    #[error(
        "final normalization operation {operation} requires the explicit normalization execution boundary"
    )]
    NormalizationExecutionBackendRequired { operation: usize },
    #[error("final normalization operation {operation} violates its numerical or weight contract")]
    NormalizationContract { operation: usize },
    #[error("final normalization operation {operation} backend failed during {phase:?}")]
    NormalizationBackend {
        operation: usize,
        phase: atlas_backends::NumericalExecutionOperation,
        #[source]
        source: BackendError,
    },
    #[error("single-token forward pass has an invalid operation or topology contract")]
    ForwardContract,
    #[error("cannot reserve bounded host logits buffer")]
    LogitsHostAllocation {
        #[source]
        source: std::collections::TryReserveError,
    },
    #[error("operation {operation} failed bounded logits readback")]
    LogitsReadback {
        operation: usize,
        #[source]
        source: BackendError,
    },
    #[error("next-token selection requires at least one vocabulary logit")]
    EmptyLogitsSelection,
    #[error(
        "next-token selection encountered non-finite logit (bits={bits:#010x}) at vocabulary index {vocabulary_index}"
    )]
    NonFiniteLogit { vocabulary_index: usize, bits: u32 },
    #[error("forward cleanup failed after an earlier error")]
    ForwardCleanup {
        #[source]
        primary: Box<RuntimeError>,
        secondary: Box<RuntimeError>,
    },
    #[error("expert operation {operation} violates its numerical contract")]
    ExpertContract { operation: usize },
    #[error("expert operation {operation} backend failed during {phase:?}")]
    ExpertBackend {
        operation: usize,
        phase: atlas_backends::NumericalExecutionOperation,
        #[source]
        source: BackendError,
    },
    #[error("expert cleanup failed after an earlier error")]
    ExpertCleanup {
        #[source]
        primary: Box<RuntimeError>,
        secondary: Box<RuntimeError>,
    },
    #[error("selected preparation state for {group:?} changed after scheduling {expected:?}")]
    SelectedPreparationStateChanged {
        group: WeightGroupId,
        expected: crate::SelectedWeightWork,
    },
    #[error("routing cleanup failed after the primary error")]
    RoutingCleanup {
        #[source]
        primary: Box<RuntimeError>,
        secondary: Box<RuntimeError>,
    },
    #[error("operation {operation} requires the explicit routing execution boundary")]
    RoutingExecutionBackendRequired { operation: usize },
    #[error("operation {operation} has invalid or unsupported routing metadata/input")]
    RoutingContract { operation: usize },
    #[error(
        "operation {operation} router host tensor {tensor:?} is {actual:?}, expected {expected:?}"
    )]
    RouterHostTensorDType {
        operation: usize,
        tensor: TensorId,
        expected: StoredDType,
        actual: StoredDType,
    },
    #[error(
        "operation {operation} router host tensor {tensor:?} holds {actual} bytes, expected {expected}"
    )]
    RouterHostTensorLength {
        operation: usize,
        tensor: TensorId,
        expected: u64,
        actual: u64,
    },
    #[error("operation {operation} cannot execute selected experts in this milestone")]
    RoutedExecutionBackendRequired { operation: usize },
    #[error(
        "selected-group preparation requires resolve_selected_weights for operation {operation}"
    )]
    SelectedWeightResolutionRequired { operation: usize },
    #[error("operation {operation} failed score selection")]
    RoutingSelection {
        operation: usize,
        #[source]
        source: atlas_core::RoutingError,
    },
    #[error("operation {operation} failed bounded score readback")]
    RouterReadback {
        operation: usize,
        #[source]
        source: BackendError,
    },
    #[error("cannot reserve bounded router host score memory")]
    RouterHostAllocation {
        #[source]
        source: std::collections::TryReserveError,
    },
    #[error("operation {operation} requires the focused attention execution boundaries")]
    AttentionExecutionBackendRequired { operation: usize },
    #[error("attention operation {operation} has invalid or unsupported execution metadata")]
    AttentionContract { operation: usize },
    #[error(
        "attention operation {operation} needs sequence state, which does not exist at token position {position}"
    )]
    PositionRequiresSequenceState { operation: usize, position: u64 },
    #[error(
        "attention operation {operation} has no internal residual and requires the hyper-connection stream operations"
    )]
    SublayerRequiresHyperConnection { operation: usize },
    #[error("attention operation {operation} failed during {phase:?}")]
    AttentionBackend {
        operation: usize,
        phase: atlas_backends::NumericalExecutionOperation,
        #[source]
        source: BackendError,
    },
    /// At most one owner per attention intermediate is drained (11 for latent-sink
    /// attention), so this chain is bounded.
    #[error("attention cleanup failed after the primary failure")]
    AttentionCleanup {
        #[source]
        primary: Box<RuntimeError>,
        secondary: Box<RuntimeError>,
    },
    #[error(
        "numerical Execute for operation {operation} requires execute_linear_scheduler_action and a LinearExecutionBackend"
    )]
    LinearExecutionBackendRequired { operation: usize },
    #[error("linear operation {operation} has invalid {contract:?}")]
    LinearContract {
        operation: usize,
        contract: LinearContract,
    },
    #[error("linear operation {operation} failed during {phase:?}")]
    LinearBackend {
        operation: usize,
        phase: atlas_backends::LinearExecutionOperation,
        #[source]
        source: BackendError,
    },
    #[error("runtime requested {requested} device bytes but {device:?} reports {reported}")]
    DeviceCapacityExceedsReported {
        requested: u64,
        reported: u64,
        device: DeviceId,
    },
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
    GroupByteLengthOverflow { group: WeightGroupId },
    #[error("staging descriptor for weight group {group:?} was constructed more than once")]
    DuplicateGroupDescriptor { group: WeightGroupId },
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
    #[error("operation {operation} of kind {kind:?} is unsupported by the focused execution path")]
    UnsupportedOperation {
        operation: usize,
        kind: OperationKind,
    },
    #[error(
        "numerical Execute for operation {operation} requires execute_embedding_scheduler_action and an EmbeddingExecutionBackend"
    )]
    EmbeddingExecutionBackendRequired { operation: usize },
    #[error("embedding operation {operation} requires exactly one weight group, found {actual}")]
    EmbeddingGroupCount { operation: usize, actual: usize },
    #[error("embedding operation {operation} must not carry routed weight groups")]
    EmbeddingRoutedGroups { operation: usize },
    #[error("embedding operation {operation} group {group:?} has kind {actual:?}")]
    EmbeddingGroupKind {
        operation: usize,
        group: WeightGroupId,
        actual: atlas_core::WeightGroupKind,
    },
    #[error("embedding group {group:?} requires exactly one tensor, found {actual}")]
    EmbeddingTensorCount { group: WeightGroupId, actual: usize },
    #[error("embedding tensor {tensor:?} has role {actual:?}, expected Weight")]
    EmbeddingTensorRole {
        tensor: TensorId,
        actual: atlas_core::TensorRole,
    },
    #[error("embedding tensor {tensor:?} has rank {actual}, expected 2")]
    EmbeddingTensorRank { tensor: TensorId, actual: usize },
    #[error("embedding tensor {tensor:?} has unsupported dtype {actual:?}")]
    EmbeddingTensorDType {
        tensor: TensorId,
        actual: StoredDType,
    },
    #[error("embedding tensor {tensor:?} byte geometry overflowed")]
    EmbeddingByteOverflow { tensor: TensorId },
    #[error("embedding tensor {tensor:?} owns {actual} bytes instead of {expected}")]
    EmbeddingByteMismatch {
        tensor: TensorId,
        expected: u64,
        actual: u64,
    },
    #[error("embedding token {token:?} is outside vocabulary {vocabulary}")]
    EmbeddingTokenOutOfBounds {
        token: atlas_core::TokenId,
        vocabulary: u64,
    },
    #[error("activation output byte geometry overflowed for tensor {tensor:?}")]
    ActivationByteOverflow { tensor: TensorId },
    #[error("activation needs {required} bytes but only {available} are available")]
    InsufficientActivationCapacity { required: u64, available: u64 },
    #[error("activation store operation failed for {activation:?}")]
    ActivationStore {
        activation: ActivationId,
        #[source]
        source: ActivationStoreError,
    },
    #[error("device allocation failed for activation {activation:?}")]
    ActivationAllocation {
        activation: ActivationId,
        #[source]
        source: BackendError,
    },
    #[error(
        "embedding execution failed for operation {operation}, token {token:?}, activation {activation:?}"
    )]
    EmbeddingExecution {
        operation: usize,
        token: atlas_core::TokenId,
        activation: ActivationId,
        #[source]
        source: BackendError,
    },
    #[error(
        "embedding synchronization failed for operation {operation}, activation {activation:?}"
    )]
    EmbeddingSynchronize {
        operation: usize,
        activation: ActivationId,
        #[source]
        source: BackendError,
    },
    #[error(
        "activation release failed for {activation:?} with {additional_failures} further failures"
    )]
    ActivationRelease {
        activation: ActivationId,
        additional_failures: usize,
        #[source]
        source: BackendError,
    },
    #[error(
        "activation cleanup for {activation:?} failed after {primary}; release={release:?}, additional_release_failures={additional_release_failures}, store={store:?}, additional_store_failures={additional_store_failures}"
    )]
    ActivationCleanup {
        activation: ActivationId,
        #[source]
        primary: Box<RuntimeError>,
        release: Option<Box<BackendError>>,
        additional_release_failures: usize,
        store: Option<Box<ActivationStoreError>>,
        additional_store_failures: usize,
    },
    #[error("device store operation failed for weight group {group:?}")]
    DeviceStore {
        group: WeightGroupId,
        #[source]
        source: DeviceStoreError,
    },
    #[error(
        "device group {group:?} needs {required} bytes but only {available} bytes are available"
    )]
    InsufficientDeviceCapacity {
        group: WeightGroupId,
        required: u64,
        available: u64,
    },
    #[error(
        "device residency/store invariant failed for {group:?}: state {device:?}, allocations present {store_present}"
    )]
    DeviceStoreResidencyMismatch {
        group: WeightGroupId,
        device: TierState,
        store_present: bool,
    },
    #[error("device store contents disagree with residency state {device:?} for {group:?}")]
    DeviceStoreContentsMismatch {
        group: WeightGroupId,
        device: TierState,
        #[source]
        source: DeviceStoreError,
    },
    #[error("device residency state {device:?} cannot execute this action for {group:?}")]
    DeviceStateNotReady {
        group: WeightGroupId,
        device: TierState,
    },
    #[error("host residency state {host:?} cannot source a device transfer for {group:?}")]
    HostSourceNotReady {
        group: WeightGroupId,
        host: TierState,
    },
    #[error("host group {group:?} is missing staged tensor {tensor:?}")]
    MissingHostTensor {
        group: WeightGroupId,
        tensor: TensorId,
    },
    #[error("device allocation failed for tensor {tensor:?} in weight group {group:?}")]
    DeviceAllocation {
        group: WeightGroupId,
        tensor: TensorId,
        #[source]
        source: BackendError,
    },
    #[error("host-to-device transfer failed for tensor {tensor:?} in weight group {group:?}")]
    DeviceTransfer {
        group: WeightGroupId,
        tensor: TensorId,
        #[source]
        source: BackendError,
    },
    #[error("device synchronization failed for weight group {group:?}")]
    DeviceSynchronize {
        group: WeightGroupId,
        #[source]
        source: BackendError,
    },
    #[error(
        "device release failed for weight group {group:?} with {additional_failures} further failures"
    )]
    DeviceRelease {
        group: WeightGroupId,
        additional_failures: usize,
        #[source]
        source: BackendError,
    },
    #[error(
        "device recovery invariant failed for {group:?}: allocations present {store_present}, reservation {reservation_group:?}"
    )]
    DeviceRecoveryStoreMismatch {
        group: WeightGroupId,
        store_present: bool,
        reservation_group: Option<WeightGroupId>,
    },
    #[error("device cleanup for {group:?} did not complete")]
    DeviceCleanup {
        group: WeightGroupId,
        #[source]
        detail: Box<DeviceCleanupFailure>,
    },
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
mod tests {
    use std::error::Error;

    use atlas_backends::BackendError;
    use atlas_core::ActivationId;

    use super::{ActivationStoreError, RuntimeError, SchedulerError};

    #[test]
    fn activation_cleanup_exposes_primary_source_chain_and_cleanup_summary() {
        let activation = ActivationId::new(9);
        let error = RuntimeError::ActivationCleanup {
            activation,
            primary: Box::new(RuntimeError::Scheduler(SchedulerError::UnknownOperation {
                operation_index: 17,
            })),
            release: Some(Box::new(BackendError::ZeroByteDeviceAllocation)),
            additional_release_failures: 2,
            store: Some(Box::new(ActivationStoreError::MissingReservation {
                id: activation,
            })),
            additional_store_failures: 3,
        };

        let primary = match error.source() {
            Some(value) => value,
            None => panic!("activation cleanup did not expose its primary error"),
        };
        let primary_runtime = match primary.downcast_ref::<Box<RuntimeError>>() {
            Some(value) => value.as_ref(),
            None => panic!("cleanup source is not RuntimeError: {primary:?}"),
        };
        assert!(matches!(
            primary_runtime,
            RuntimeError::Scheduler(SchedulerError::UnknownOperation {
                operation_index: 17,
            })
        ));
        assert!(matches!(
            primary
                .source()
                .and_then(|value| value.downcast_ref::<SchedulerError>()),
            Some(SchedulerError::UnknownOperation {
                operation_index: 17,
            })
        ));

        let display = error.to_string();
        assert!(display.contains("schedule action construction failed"));
        assert!(display.contains("release=Some"));
        assert!(display.contains("additional_release_failures=2"));
        assert!(display.contains("store=Some"));
        assert!(display.contains("additional_store_failures=3"));
    }
}

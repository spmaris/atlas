use super::*;

#[derive(Debug, Error)]
pub enum RuntimeError {
    #[error("the plan declares an invalid residual stream topology")]
    StreamTopology { source: atlas_core::PlanError },
    #[error("stream operation {operation} requires the hyper-connection execution boundary")]
    StreamExecutionBackendRequired { operation: usize },
    #[error("stream operation {operation} violates its numerical, weight or input contract")]
    StreamContract { operation: usize },
    #[error("stream operation {operation} backend failed during {phase:?}")]
    StreamBackend {
        operation: usize,
        phase: atlas_backend::NumericalExecutionOperation,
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
        phase: atlas_backend::NumericalExecutionOperation,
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
        phase: atlas_backend::NumericalExecutionOperation,
        #[source]
        source: BackendError,
    },
    #[error("single-token forward pass has an invalid operation or topology contract")]
    ForwardContract,
    #[error("cannot reserve bounded host logits buffer")]
    LogitsHostAllocation {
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
        phase: atlas_backend::NumericalExecutionOperation,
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
    #[error("operation {operation} router tensor {tensor:?} is {actual:?}, expected {expected:?}")]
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
    #[error("selected preparation requires resolve_selected_weights for operation {operation}")]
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
        phase: atlas_backend::NumericalExecutionOperation,
        #[source]
        source: BackendError,
    },
    /// At most one owner per attention intermediate is drained (11 for latent-sink attention), so this chain is bounded.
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
        phase: atlas_backend::LinearExecutionOperation,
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
    #[error("KV-cache operation failed")]
    KvCache(#[source] Box<KvCacheFailure>),
    #[error("attention over a KV cache failed")]
    KvAttention(#[source] Box<KvAttentionError>),
    #[error("token generation failed")]
    Generation(#[source] Box<GenerationError>),
    #[error("device store operation failed for weight group {group:?}")]
    DeviceStore {
        group: WeightGroupId,
        #[source]
        source: DeviceStoreError,
    },
    #[error("device group {group:?} needs {required} bytes but {available} bytes are available")]
    InsufficientDeviceCapacity {
        group: WeightGroupId,
        required: u64,
        available: u64,
    },
    #[error("resident routed groups need {required} bytes but {available} bytes are free")]
    ResidentWeightsDoNotFit { required: u64, available: u64 },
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
    #[error(transparent)]
    DeferredSynchronize(DeferredSynchronizeFailure),
    #[error(transparent)]
    InvalidGroupMember(InvalidGroupMember),
    #[error(transparent)]
    Qwen4StateMismatch(Qwen4StateMismatch),
    #[error(transparent)]
    ParallelSummationRequiresPack(ParallelSummationRequiresPack),
    #[error(transparent)]
    DraftVocabulary(#[from] DraftVocabularyError),
    #[error(transparent)]
    Engram(#[from] EngramError),
    #[error(transparent)]
    HostAttention(#[from] HostAttentionError),
}

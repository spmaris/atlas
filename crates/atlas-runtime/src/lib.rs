#![allow(
    clippy::question_mark,
    reason = "Atlas requires explicit match-based Result propagation at subsystem boundaries"
)]

mod activation_store;
#[cfg(test)]
pub(crate) use atlas_testkit::deepseek_adapter_fixture as adapter_fixture;
mod device_store;
mod draft_adaptive;
mod error;
mod generation;
#[cfg(test)]
pub(crate) use atlas_testkit::latent_fixture as fixture;
mod host_store;
mod kv_cache_store;
mod observability;
#[cfg(test)]
pub(crate) use atlas_oracle as oracle;
pub use observability::ExpertMeasurements;
mod residency;
mod runtime;
mod sampling;
mod scheduler;
pub use atlas_core::RoutingDecision;
pub use observability::RoutingMeasurements;
pub use observability::{
    CleanupStatus, PreparationMeasurements, ResolutionResult, WeightMovement, WeightResolution,
    WeightResolutionOutcome, WeightSource,
};
pub use observability::{TokenExecution, TokenSummary};

pub use activation_store::{
    ActivationRowsView, ActivationStoreCapacity, ActivationStoreCommitFailure, DeviceActivation,
    DeviceActivationSpan, DeviceActivationStore, OwnedActivationAllocation, StagedDeviceActivation,
};
pub use device_store::{
    DeviceAllocationSpan, DeviceStore, DeviceStoreCapacity, DeviceStoreCommitFailure,
    DeviceTensorBuffer, DeviceWeightGroup, OwnedDeviceAllocation, StagedDeviceWeightGroup,
};
pub use error::{
    ActivationRowsViewError, ActivationStoreError, DeferredSynchronizeFailure,
    DeviceCleanupFailure, DeviceStoreError, DraftVocabularyError, EngramError, GenerationError,
    HostAttentionError, HostStoreError, InvalidGroupMember, KvAttentionError, KvCacheFailure,
    KvCacheStoreError, KvCacheViewError, LinearContract, ParallelSummationRequiresPack,
    ParkingError, Qwen4StateMismatch, ResidencyError, RuntimeDeviceCapacityError, RuntimeError,
    SchedulerError,
};
pub use generation::{
    DraftHook, DraftPolicy, DraftStats, GenerationControl, GenerationObserver, GenerationOutcome,
    GenerationRequest, GenerationStep, GenerationStopReason, MAX_DRAFT_DEPTH, logits_digest,
};
pub use host_store::{HostStore, HostStoreCapacity, HostTensorBuffer, HostWeightGroup};
pub use kv_cache_store::{
    DeviceKvCache, DeviceKvCacheSpan, KvCacheCommitFailure, KvCacheExtension,
    KvCacheExtensionViewMut, KvCacheGeometry, KvCacheGeometryFactor, KvCacheRole, KvCacheRowsView,
    KvCacheStore, KvCacheStoreCapacity, OwnedKvCacheAllocation, StagedKvCache,
};
pub use residency::{
    BackingState, FailureKind, ResidencyManager, ResidencyState, ResidencyTier,
    ResidencyTransition, TierFailure, TierState,
};
pub use runtime::EmbeddingSource;
pub use runtime::RequiredPreloadSummary;
pub use runtime::RouterActionOutcome;
pub use runtime::StageSynchronization;
pub use runtime::WeightEvictionPolicy;
pub use runtime::forward::{
    ForwardOutcome, LARGE_PROMPT_CHUNK_ROWS, PROMPT_CHUNK_ROWS, generation_kv_bytes,
    generation_kv_geometries, generation_state_bytes, qwen4_attention_layer_count,
    qwen4_draft_bytes, qwen4_fast_attention_bytes, qwen4_host_attention_layers,
    qwen4_host_rows_bytes, qwen4_streams_bytes, qwen4_streams_bytes_with, select_next_token,
    sequence_reuse_bytes,
};
pub use runtime::{
    ActivationEvictionOutcome, DeviceEvictionOutcome, HostEvictionOutcome, KvCacheEvictionOutcome,
    Runtime, RuntimeDeviceCapacity, SchedulerActionOutcome,
};
pub use runtime::{LayerSelection, PositionSelections};
pub use runtime::{
    PAYLOAD_BUFFER_BYTES, device_weight_bytes_within, host_staging_bytes, resident_weight_bytes,
    routed_weight_bytes,
};
pub use runtime::{Qwen4Hidden, Qwen4Streams, StreamOutput, StreamToken, StreamWants, draft_top1};
pub use runtime::{Qwen4Split, Qwen4State};
pub use sampling::{
    SamplingConfig, SamplingError, TokenChoice, TokenSampler, TokenSelection, sample_token,
};
pub use scheduler::SelectedWeightWork;
pub use scheduler::{
    CompressorCaches, OperationInput, Scheduler, SchedulerAction, SharedRowCaches,
};

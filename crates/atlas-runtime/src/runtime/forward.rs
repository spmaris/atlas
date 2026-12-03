#[cfg(test)]
mod corrections_tests;

#[cfg(test)]
mod hyper_connection_tests;

#[cfg(test)]
mod latent_attention_tests;

#[cfg(test)]
mod qat_tests;

#[cfg(test)]
#[allow(
    dead_code,
    reason = "the shared forward oracle is included whole; this module uses a subset"
)]
mod shared_expert_tests;

use std::time::Instant;

use atlas_backend::{
    ActivationQuantizationExecutionBackend, BackendError, Bf16RoundingExecutionBackend,
    BlockScaledFp8LinearBackend, BoundedF32ReadbackBackend, CompressorPoolExecutionBackend,
    DeviceAllocation, DeviceAllocationView, DeviceAllocationViewMut, DeviceCopyExecutionBackend,
    DeviceId, DeviceMemoryBackend, EmbeddingExecutionBackend, GatedProductExecutionBackend,
    HyperConnectionExecutionBackend, KvFakeQuantizationExecutionBackend, LinearExecutionBackend,
    MultiplyExecutionBackend, NumericalExecutionOperation, PackedF4ExecutionBackend,
    ResidualExecutionBackend, RmsNormalizationExecutionBackend, RotaryExecutionBackend,
    RouterScoreReadbackBackend, ScaleExecutionBackend, SiluExecutionBackend,
    SingleTokenAttentionExecutionBackend, SinkAttentionExecutionBackend,
    TailRotaryExecutionBackend, UnweightedRmsNormalizationExecutionBackend,
};
use atlas_core::{
    ActivationId, AttentionPlan, ExecutionContext, KvCacheId, NormalizationPlan, OperationKind,
    RmsNormalizationPlan, StoredDType, TensorId, TensorRole, TokenId, TokenPosition, WeightGroupId,
    WeightGroupKind,
};

use super::quantization_execution::{Timing, round_bf16_in_place};
use super::wait_unless_deferred;
#[cfg(test)]
use crate::ActivationStoreError;
use crate::{
    CleanupStatus, DeviceActivationSpan, DeviceActivationStore, DeviceStore, OperationInput,
    PreparationMeasurements, Runtime, RuntimeError, SchedulerAction, SchedulerActionOutcome,
    StagedDeviceActivation, TierState, TokenExecution, TokenSummary,
    runtime::{cancel_activation_reservation, cleanup_staged_activation},
};
mod views;
use self::views::weight_view_1d;
mod final_normalization;
mod forward_plan;
mod generation;
use self::generation::LayerCaches;
pub use self::generation::{generation_kv_bytes, generation_kv_geometries};
mod residual;
mod token_forward;
mod token_window;
pub use self::token_forward::{ForwardOutcome, select_next_token};
pub(crate) use self::views::activation_view_1d;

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

use atlas_backend::ModelBackend;
use atlas_backend::{
    BackendError, Bf16RoundingExecutionBackend, DeviceAllocation, DeviceAllocationView,
    DeviceAllocationViewMut, DeviceId, DeviceMemoryBackend, NumericalExecutionOperation,
    ResidualExecutionBackend, RmsNormalizationExecutionBackend,
};
use atlas_core::{
    ActivationId, AttentionPlan, ExecutionContext, KvCacheId, NormalizationPlan, OperationKind,
    PreMixTiming, RmsNormalizationPlan, StoredDType, TensorId, TensorRole, TokenId, TokenPosition,
    WeightGroupId, WeightGroupKind,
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
mod language_model_head;
pub(crate) use self::generation::HeldCaches;
use self::generation::LayerCaches;
pub use self::generation::{
    LARGE_PROMPT_CHUNK_ROWS, PROMPT_CHUNK_ROWS, generation_kv_bytes, generation_kv_geometries,
    generation_state_bytes, qwen4_attention_layer_count, qwen4_draft_bytes,
    qwen4_fast_attention_bytes, qwen4_host_attention_layers, qwen4_host_rows_bytes,
    qwen4_streams_bytes, qwen4_streams_bytes_with, sequence_reuse_bytes,
};
pub(crate) use self::generation::{RowsPlace, check_host_layers, rows_place};
mod prefill_batch;
pub(super) use prefill_batch::{GROUPED_PROMPT_ROWS, PREFILL_LANES};
mod residual;
mod token_forward;
mod token_window;
mod unsupported;
pub use self::token_forward::{ForwardOutcome, select_next_token};
use self::unsupported::{operation_is_qwen4_kind, plan_is_qwen4_kind};
pub(crate) use self::views::activation_view_1d;

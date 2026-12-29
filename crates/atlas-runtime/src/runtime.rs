use std::{
    collections::{BTreeMap, BTreeSet},
    time::Instant,
};

use atlas_backend::{
    BackendError, DeviceAllocation, DeviceAllocationView, DeviceAllocationViewMut,
    DeviceMemoryBackend, EmbeddingExecutionBackend,
};
use atlas_checkpoint::{CheckpointIndex, IndexedTensor};
use atlas_core::{
    ActivationId, KvCacheId, ModelPlan, OperationKind, StoredDType, TensorId, TensorRole,
    WeightGroupId, WeightGroupKind,
};
use std::sync::Arc;

use crate::{
    ActivationStoreCapacity, ActivationStoreError, DeviceActivationSpan, DeviceActivationStore,
    DeviceAllocationSpan, DeviceCleanupFailure, DeviceStore, DeviceStoreCapacity, DeviceStoreError,
    DeviceTensorBuffer, FailureKind, HostStore, HostStoreCapacity, HostTensorBuffer,
    KvCacheFailure, KvCacheStore, KvCacheStoreCapacity, OperationInput, OwnedActivationAllocation,
    OwnedDeviceAllocation, OwnedKvCacheAllocation, ResidencyManager, ResidencyState,
    ResidencyTransition, RoutingDecision, RuntimeError, Scheduler, SchedulerAction,
    StagedDeviceActivation, StagedDeviceWeightGroup, StagedKvCache, TierState,
};

mod attention_execution;
mod expert_execution;
pub(crate) mod forward;
mod latent_attention_execution;
mod position_selections;
pub use position_selections::{LayerSelection, PositionSelections};
mod routing_execution;
pub use routing_execution::RouterActionOutcome;
mod cache_domain;
mod capacity;
mod embedding_source;
mod engram;
pub use self::embedding_source::EmbeddingSource;
mod embedding_rows;
mod eviction;
mod host_recovery;
mod host_residency;
mod host_staging;
mod hyper_connection_execution;
mod kv_cache;
mod linear_arithmetic;
mod linear_execution;
mod operation;
mod payload_buffer_pool;
mod payload_prefetch;
mod payload_readers;
mod payload_source;
mod required_preload;
mod resident_routed;
mod scheduler_actions;
pub use self::required_preload::RequiredPreloadSummary;
pub use self::scheduler_actions::SchedulerActionOutcome;
mod launched_weights;
mod stage_synchronization;
mod summation;
mod weight_eviction;
mod weight_ordering;
mod weight_residency;
pub use self::host_staging::{
    device_weight_bytes_within, host_staging_bytes, resident_weight_bytes, routed_weight_bytes,
};
pub use self::payload_prefetch::PAYLOAD_BUFFER_BYTES;
pub use self::stage_synchronization::StageSynchronization;
pub(crate) use self::stage_synchronization::wait_unless_deferred;
pub use self::weight_eviction::WeightEvictionPolicy;
mod quantization_execution;
mod qwen4;
use self::host_residency::{build_expected_groups, mark_shared_ranges};
pub use self::qwen4::{
    Qwen4Hidden, Qwen4Split, Qwen4State, Qwen4Streams, StreamOutput, StreamToken, StreamWants,
    draft_top1,
};
use self::weight_eviction::Tier;
mod device_residency;
mod device_spares;
#[cfg(test)]
use self::device_residency::{fail_committed_device_group, fail_device_staging};
mod cleanup;
pub use self::capacity::RuntimeDeviceCapacity;
use self::cleanup::{
    DeviceCleanup, ReleaseFailures, quarantine_uncertain_bytes, release_activation_allocations,
    release_all, release_kv_cache_allocations,
};
pub(crate) use self::cleanup::{cancel_activation_reservation, cleanup_staged_activation};
pub use self::eviction::{ActivationEvictionOutcome, DeviceEvictionOutcome, HostEvictionOutcome};
pub use self::kv_cache::KvCacheEvictionOutcome;

struct ExpectedWeightTensor {
    id: TensorId,
    logical_name: String,
    /// Bytes of the member (the tensor, or one leading index of it).
    byte_len: u64,
    /// Where the member starts in the checkpoint tensor, and the bytes of
    /// that whole tensor; zero and `byte_len` for a whole-tensor member.
    byte_offset: u64,
    tensor_byte_len: u64,
    role: TensorRole,
    stored_dtype: StoredDType,
    /// The member's effective shape.
    shape: Vec<u64>,
    /// This member and the next lie interleaved in one checkpoint range, so
    /// one read gives both.
    shares_range_with_next: bool,
}

struct ExpectedWeightGroup {
    kind: WeightGroupKind,
    tensors: Vec<ExpectedWeightTensor>,
    tensor_ids: BTreeSet<TensorId>,
    byte_len: u64,
}

pub struct Runtime<B: DeviceMemoryBackend> {
    plan: Arc<ModelPlan>,
    weights: weight_residency::WeightResidency<B::Allocation>,
    activation_store: DeviceActivationStore<B::Allocation>,
    kv_cache_store: KvCacheStore<B::Allocation>,
    device_memory: B,
    stage_sync: stage_synchronization::StageSynchronizationState<B::Allocation>,
    payloads: payload_source::PayloadSource,
    embedding: embedding_source::EmbeddingState<B::Allocation>,
    engram: engram::EngramState,
    retained: qwen4::RetainedSequence<B::Allocation>,
    prompt_chunk: u64,
    /// Attention layers whose keys and values are in pinned host memory.
    host_attention_layers: u64,
    /// Those rows, when they were reserved at the start.
    host_rows: Option<qwen4::HostRowsReservation<B::Allocation>>,
    prompt_lanes: usize,
    grouped_prompt_rows: usize,
    linear_arithmetic: atlas_core::LinearArithmetic,
    draft: Option<qwen4::DraftNorms<B::Allocation>>,
    draft_vocabulary: Option<qwen4::DraftVocabulary<B::Allocation>>,
    draft_hook: Option<crate::DraftHook>,
    draft_stats: Option<crate::DraftStats>,
    /// Wall nanoseconds of each decode-loop walk of the last drafting generation.
    draft_walks: Vec<u64>,
}

impl<B: DeviceMemoryBackend> Runtime<B> {
    pub fn new(
        plan: ModelPlan,
        checkpoint: CheckpointIndex,
        host_store_capacity: HostStoreCapacity,
        device_capacity: RuntimeDeviceCapacity,
        device_memory: B,
    ) -> Result<Self, RuntimeError> {
        match plan.quantized_input_policy() {
            atlas_core::QuantizedInputPolicy::NoneF32 => {}
            policy @ atlas_core::QuantizedInputPolicy::DynamicBlockFp8Ue8m0(declared) => {
                // The policy is data on the plan; the runtime executes it only where the
                // whole plan has defined quantized arithmetic.
                if !quantization_execution::policy_is_executable(&plan, declared) {
                    return Err(RuntimeError::UnsupportedQuantizedInputPolicy { policy });
                }
            }
        }
        match plan.validate_stream_topology() {
            Ok(()) => {}
            Err(source) => return Err(RuntimeError::StreamTopology { source }),
        }
        for tensor in plan.tensors() {
            let indexed = match checkpoint.tensor_by_name(tensor.name()) {
                Some(value) => value,
                None => {
                    return Err(RuntimeError::UnresolvedTensor {
                        tensor: tensor.id(),
                        name: tensor.name().to_owned(),
                    });
                }
            };
            if tensor.stored_dtype() != indexed.dtype() {
                return Err(RuntimeError::TensorDTypeMismatch {
                    tensor: tensor.id(),
                    plan_dtype: tensor.stored_dtype(),
                    checkpoint_dtype: indexed.dtype(),
                });
            }
            if tensor.shape() != indexed.shape() {
                return Err(RuntimeError::TensorShapeMismatch {
                    tensor: tensor.id(),
                    plan_shape: tensor.shape().to_vec(),
                    checkpoint_shape: indexed.shape().to_vec(),
                });
            }
        }
        let mut expected_groups = match build_expected_groups(&plan) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        mark_shared_ranges(&mut expected_groups, &checkpoint);
        if device_capacity.total_bytes() > device_memory.device().total_memory() {
            return Err(RuntimeError::DeviceCapacityExceedsReported {
                requested: device_capacity.total_bytes(),
                reported: device_memory.device().total_memory(),
                device: device_memory.device().id(),
            });
        }
        let residency = ResidencyManager::new(plan.weight_groups().map(|group| group.id()));
        let device_id = device_memory.device().id();
        let checkpoint = Arc::new(checkpoint);
        let payload_readers = payload_readers::PayloadReaders::new(Arc::clone(&checkpoint));
        let pool = payload_buffer_pool::PayloadBufferPool::for_plan(&plan);
        Ok(Self {
            engram: engram::EngramState::new(&plan),
            plan: Arc::new(plan),
            weights: weight_residency::WeightResidency {
                residency,
                host_store: HostStore::new(host_store_capacity),
                device_store: DeviceStore::new(device_capacity.weights(), device_id),
                expected_groups,
                eviction: weight_eviction::WeightEvictionState::default(),
            },
            activation_store: DeviceActivationStore::new(device_capacity.activations(), device_id),
            kv_cache_store: KvCacheStore::new(device_capacity.kv_caches(), device_id),
            device_memory,
            stage_sync: stage_synchronization::StageSynchronizationState::new(),
            payloads: payload_source::PayloadSource {
                checkpoint,
                prefetch: payload_prefetch::PayloadPrefetch::default(),
                readers: payload_readers,
                pool,
                reads: qwen4::ReadStore::default(),
                embedding_rows: embedding_rows::EmbeddingRowCache::default(),
            },
            embedding: embedding_source::EmbeddingState::new(),
            retained: qwen4::RetainedSequence::default(),
            draft: None,
            draft_vocabulary: None,
            draft_hook: None,
            draft_stats: None,
            draft_walks: Vec::new(),
            prompt_chunk: forward::PROMPT_CHUNK_ROWS,
            host_attention_layers: 0,
            host_rows: None,
            prompt_lanes: forward::PREFILL_LANES,
            grouped_prompt_rows: forward::GROUPED_PROMPT_ROWS,
            linear_arithmetic: atlas_core::LinearArithmetic::Precise,
        })
    }

    #[must_use]
    pub fn plan(&self) -> &ModelPlan {
        &self.plan
    }

    #[must_use]
    pub const fn host_store(&self) -> &HostStore {
        &self.weights.host_store
    }

    #[must_use]
    pub const fn device_store(&self) -> &DeviceStore<B::Allocation> {
        &self.weights.device_store
    }

    #[must_use]
    pub const fn device_memory(&self) -> &B {
        &self.device_memory
    }

    #[must_use]
    pub const fn activation_store(&self) -> &DeviceActivationStore<B::Allocation> {
        &self.activation_store
    }

    #[must_use]
    pub const fn kv_cache_store(&self) -> &KvCacheStore<B::Allocation> {
        &self.kv_cache_store
    }

    #[must_use]
    pub fn residency_state(&self, group: WeightGroupId) -> Option<ResidencyState> {
        self.weights.residency.state(group)
    }

    #[must_use]
    pub fn indexed_tensor(&self, logical_name: &str) -> Option<&IndexedTensor> {
        self.payloads.indexed_tensor(logical_name)
    }
}

/// Saturating rather than failing: a diagnostic must never become a new error
/// path.
fn elapsed_microseconds(started: Instant) -> u64 {
    let converted = u64::try_from(started.elapsed().as_micros());
    if let Ok(value) = converted {
        return value;
    }
    u64::MAX
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod device_invariant_tests;

#[cfg(test)]
mod embedding_rows_tests;

#[cfg(test)]
mod payload_buffer_pool_tests;

#[cfg(test)]
mod weight_ordering_tests;

#[cfg(test)]
mod launched_weights_tests;

#[cfg(test)]
mod launched_weights_stage_tests;

#[cfg(all(test, feature = "rocm"))]
mod launched_weights_rocm_tests;

#[cfg(test)]
mod early_launch_tests;

#[cfg(all(test, feature = "rocm"))]
mod early_launch_rocm_tests;

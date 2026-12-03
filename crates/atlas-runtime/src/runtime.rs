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
mod routing_execution;
pub use routing_execution::RouterActionOutcome;
mod capacity;
mod eviction;
mod host_residency;
mod hyper_connection_execution;
mod kv_cache;
mod linear_execution;
mod operation;
mod payload_buffer_pool;
mod payload_prefetch;
mod payload_readers;
mod stage_synchronization;
mod weight_eviction;
pub use self::stage_synchronization::StageSynchronization;
pub(crate) use self::stage_synchronization::wait_unless_deferred;
pub use self::weight_eviction::WeightEvictionPolicy;
mod quantization_execution;
use self::host_residency::stored_byte_len;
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

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SchedulerActionOutcome {
    HostLoaded {
        group: WeightGroupId,
        bytes: u64,
    },
    HostCacheHit {
        group: WeightGroupId,
        bytes: u64,
    },
    DeviceLoaded {
        group: WeightGroupId,
        bytes: u64,
    },
    DeviceCacheHit {
        group: WeightGroupId,
        bytes: u64,
    },
    Executed {
        operation_index: usize,
        activation: ActivationId,
        logical_dtype: StoredDType,
        shape: [u64; 2],
        byte_len: u64,
    },
    /// `StreamMix` publishes two activations: the site-normalized mixed row
    /// `[1, hidden]` and the coefficients `[1, streams + streams^2]`.
    StreamMixed {
        operation_index: usize,
        mixed: ActivationId,
        coefficients: ActivationId,
        hidden: u64,
        coefficient_features: u64,
    },
}

struct ExpectedWeightTensor {
    id: TensorId,
    logical_name: String,
    byte_len: u64,
    role: TensorRole,
    stored_dtype: StoredDType,
    shape: Vec<u64>,
}

struct ExpectedWeightGroup {
    kind: WeightGroupKind,
    tensors: Vec<ExpectedWeightTensor>,
    tensor_ids: BTreeSet<TensorId>,
    byte_len: u64,
}

pub struct Runtime<B: DeviceMemoryBackend> {
    plan: ModelPlan,
    checkpoint: Arc<CheckpointIndex>,
    residency: ResidencyManager,
    host_store: HostStore,
    device_store: DeviceStore<B::Allocation>,
    activation_store: DeviceActivationStore<B::Allocation>,
    kv_cache_store: KvCacheStore<B::Allocation>,
    device_memory: B,
    expected_groups: BTreeMap<WeightGroupId, ExpectedWeightGroup>,
    weight_eviction: weight_eviction::WeightEvictionState,
    stage_sync: stage_synchronization::StageSynchronizationState<B::Allocation>,
    payload_prefetch: payload_prefetch::PayloadPrefetch,
    payload_readers: payload_readers::PayloadReaders,
    payload_pool: payload_buffer_pool::PayloadBufferPool,
    device_spares: Vec<OwnedDeviceAllocation<B::Allocation>>,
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
        let expected_groups = match build_expected_groups(&plan) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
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
        Ok(Self {
            plan,
            checkpoint,
            residency,
            host_store: HostStore::new(host_store_capacity),
            device_store: DeviceStore::new(device_capacity.weights(), device_id),
            activation_store: DeviceActivationStore::new(device_capacity.activations(), device_id),
            kv_cache_store: KvCacheStore::new(device_capacity.kv_caches(), device_id),
            device_memory,
            expected_groups,
            weight_eviction: weight_eviction::WeightEvictionState::default(),
            stage_sync: stage_synchronization::StageSynchronizationState::new(),
            payload_prefetch: payload_prefetch::PayloadPrefetch::default(),
            payload_readers,
            payload_pool: payload_buffer_pool::PayloadBufferPool::default(),
            device_spares: Vec::new(),
        })
    }

    #[must_use]
    pub const fn plan(&self) -> &ModelPlan {
        &self.plan
    }

    #[must_use]
    pub const fn host_store(&self) -> &HostStore {
        &self.host_store
    }

    #[must_use]
    pub const fn device_store(&self) -> &DeviceStore<B::Allocation> {
        &self.device_store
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

    pub fn next_actions(
        &self,
        operation_index: usize,
        input: Option<OperationInput>,
        routing: Option<&RoutingDecision>,
    ) -> Result<Vec<SchedulerAction>, RuntimeError> {
        if let (Some(input), Some(operation)) = (input, self.plan.operations().get(operation_index))
        {
            let position = input.execution().token_position().value();
            let needs_state = match (operation.kind(), operation.attention()) {
                (
                    OperationKind::Attention { .. },
                    Some(atlas_core::AttentionPlan::LatentSink(latent)),
                ) if (latent.is_window_only()
                    && matches!(input, OperationInput::ActivationWithKvCache { .. }))
                    || ((latent.compressor_only().is_some()
                        || latent.indexed_compressor().is_some())
                        && matches!(input, OperationInput::ActivationWithKvCaches { .. })) =>
                {
                    false
                }
                (OperationKind::Attention { .. }, Some(attention)) => {
                    attention.requires_sequence_state()
                }
                _ => false,
            };
            if needs_state && position > 0 {
                return Err(RuntimeError::PositionRequiresSequenceState {
                    operation: operation_index,
                    position,
                });
            }
        }
        match Scheduler::next_actions(&self.plan, operation_index, &self.residency, input, routing)
        {
            Ok(value) => Ok(value),
            Err(source) => Err(RuntimeError::Scheduler(source)),
        }
    }

    pub fn execute_scheduler_action(
        &mut self,
        action: SchedulerAction,
    ) -> Result<SchedulerActionOutcome, RuntimeError> {
        match action {
            SchedulerAction::PrepareSelectedGroup {
                operation_index, ..
            } => Err(RuntimeError::SelectedWeightResolutionRequired {
                operation: operation_index,
            }),
            SchedulerAction::ExecuteRouted {
                operation_index, ..
            } => Err(RuntimeError::RoutedExecutionBackendRequired {
                operation: operation_index,
            }),
            SchedulerAction::EnsureHost {
                group,
                operation_index,
                execution,
            } => self.ensure_host_group(group, operation_index, execution),
            SchedulerAction::EnsureDevice {
                group,
                operation_index,
                execution,
            } => self.ensure_device_group(group, operation_index, execution),
            SchedulerAction::Execute {
                operation_index, ..
            } => match self
                .plan
                .operations()
                .get(operation_index)
                .map(|operation| operation.kind())
            {
                Some(OperationKind::LanguageModelHead) => {
                    Err(RuntimeError::LinearExecutionBackendRequired {
                        operation: operation_index,
                    })
                }
                Some(OperationKind::Routing { .. }) => {
                    Err(RuntimeError::RoutingExecutionBackendRequired {
                        operation: operation_index,
                    })
                }
                Some(OperationKind::Attention { .. }) => {
                    Err(RuntimeError::AttentionExecutionBackendRequired {
                        operation: operation_index,
                    })
                }
                Some(OperationKind::Residual { .. }) => {
                    Err(RuntimeError::ResidualExecutionBackendRequired {
                        operation: operation_index,
                    })
                }
                Some(OperationKind::FinalNormalization) => {
                    Err(RuntimeError::NormalizationExecutionBackendRequired {
                        operation: operation_index,
                    })
                }
                Some(
                    OperationKind::StreamMix { .. }
                    | OperationKind::StreamCombine { .. }
                    | OperationKind::StreamCollapse,
                ) => Err(RuntimeError::StreamExecutionBackendRequired {
                    operation: operation_index,
                }),
                _ => Err(RuntimeError::EmbeddingExecutionBackendRequired {
                    operation: operation_index,
                }),
            },
        }
    }

    #[must_use]
    pub fn residency_state(&self, group: WeightGroupId) -> Option<ResidencyState> {
        self.residency.state(group)
    }

    #[must_use]
    pub fn indexed_tensor(&self, logical_name: &str) -> Option<&IndexedTensor> {
        self.checkpoint.tensor_by_name(logical_name)
    }
}

impl<B: EmbeddingExecutionBackend> Runtime<B> {
    pub fn execute_embedding_scheduler_action(
        &mut self,
        action: SchedulerAction,
    ) -> Result<SchedulerActionOutcome, RuntimeError> {
        self.execute_embedding_scheduler_action_measured(
            action,
            &mut crate::observability::ExecutionMeasurements::default(),
        )
    }

    pub(super) fn execute_embedding_scheduler_action_measured(
        &mut self,
        action: SchedulerAction,
        measurements: &mut crate::observability::ExecutionMeasurements,
    ) -> Result<SchedulerActionOutcome, RuntimeError> {
        match action {
            action @ (SchedulerAction::EnsureHost { .. }
            | SchedulerAction::EnsureDevice { .. }
            | SchedulerAction::PrepareSelectedGroup { .. }
            | SchedulerAction::ExecuteRouted { .. }) => self.execute_scheduler_action(action),
            SchedulerAction::Execute {
                operation_index,
                input,
            } => self.execute_operation(operation_index, input, measurements),
        }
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

fn build_expected_groups(
    plan: &ModelPlan,
) -> Result<BTreeMap<WeightGroupId, ExpectedWeightGroup>, RuntimeError> {
    let mut expected_groups = BTreeMap::new();
    for group_id in plan.weight_groups().map(|group| group.id()) {
        let plan_group = match plan.weight_group(group_id) {
            Some(value) => value,
            None => return Err(RuntimeError::UnknownWeightGroup { group: group_id }),
        };
        let mut tensors = Vec::with_capacity(plan_group.members().len());
        let mut tensor_ids = BTreeSet::new();
        let mut byte_len = 0_u64;
        for member in plan_group.members() {
            let tensor_id = member.tensor();
            if !tensor_ids.insert(tensor_id) {
                return Err(RuntimeError::DuplicateGroupTensor {
                    group: group_id,
                    tensor: tensor_id,
                });
            }
            let tensor = match plan.tensor(tensor_id) {
                Some(value) => value,
                None => {
                    return Err(RuntimeError::MissingPlanTensor {
                        group: group_id,
                        tensor: tensor_id,
                    });
                }
            };
            let tensor_bytes =
                match stored_byte_len(tensor.id(), tensor.shape(), tensor.stored_dtype()) {
                    Ok(value) => value,
                    Err(error) => return Err(error),
                };
            byte_len = match byte_len.checked_add(tensor_bytes) {
                Some(value) => value,
                None => {
                    return Err(RuntimeError::GroupByteLengthOverflow { group: group_id });
                }
            };
            tensors.push(ExpectedWeightTensor {
                id: tensor.id(),
                logical_name: tensor.name().to_owned(),
                byte_len: tensor_bytes,
                role: member.role(),
                stored_dtype: tensor.stored_dtype(),
                shape: tensor.shape().to_vec(),
            });
        }
        let previous = expected_groups.insert(
            group_id,
            ExpectedWeightGroup {
                kind: plan_group.kind().clone(),
                tensors,
                tensor_ids,
                byte_len,
            },
        );
        if previous.is_some() {
            return Err(RuntimeError::DuplicateGroupDescriptor { group: group_id });
        }
    }
    Ok(expected_groups)
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod device_invariant_tests;

#[cfg(test)]
mod payload_buffer_pool_tests;

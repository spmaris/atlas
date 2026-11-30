use std::{
    collections::{BTreeMap, BTreeSet},
    time::Instant,
};

use atlas_backends::{
    BackendError, DeviceAllocation, DeviceAllocationView, DeviceAllocationViewMut,
    DeviceMemoryBackend, EmbeddingExecutionBackend,
};
use atlas_checkpoint::{CheckpointIndex, IndexedTensor};
use atlas_core::{
    ActivationId, ModelPlan, OperationKind, StoredDType, TensorId, TensorRole, WeightGroupId,
    WeightGroupKind,
};

use crate::{
    ActivationStoreCapacity, ActivationStoreError, DeviceActivationSpan, DeviceActivationStore,
    DeviceAllocationSpan, DeviceCleanupFailure, DeviceStore, DeviceStoreCapacity, DeviceStoreError,
    DeviceTensorBuffer, FailureKind, HostStore, HostStoreCapacity, HostTensorBuffer,
    OperationInput, OwnedActivationAllocation, OwnedDeviceAllocation, ResidencyManager,
    ResidencyState, ResidencyTransition, RoutingDecision, RuntimeError, Scheduler, SchedulerAction,
    StagedDeviceActivation, StagedDeviceWeightGroup, TierState,
};

#[path = "attention_execution.rs"]
mod attention_execution;
#[path = "expert_execution.rs"]
mod expert_execution;
#[path = "forward.rs"]
pub(crate) mod forward;
#[path = "latent_attention_execution.rs"]
mod latent_attention_execution;
#[path = "routing_execution.rs"]
mod routing_execution;
pub use routing_execution::RouterActionOutcome;
#[path = "hyper_connection_execution.rs"]
mod hyper_connection_execution;
#[path = "linear_execution.rs"]
mod linear_execution;
#[path = "quantization_execution.rs"]
mod quantization_execution;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RuntimeDeviceCapacity {
    weights: DeviceStoreCapacity,
    activations: ActivationStoreCapacity,
    total_bytes: u64,
}

impl RuntimeDeviceCapacity {
    #[must_use]
    pub const fn zero() -> Self {
        Self {
            weights: DeviceStoreCapacity::new(0),
            activations: ActivationStoreCapacity::new(0),
            total_bytes: 0,
        }
    }

    pub fn new(
        weights: DeviceStoreCapacity,
        activations: ActivationStoreCapacity,
    ) -> Result<Self, crate::RuntimeDeviceCapacityError> {
        match weights.bytes().checked_add(activations.bytes()) {
            Some(total_bytes) => Ok(Self {
                weights,
                activations,
                total_bytes,
            }),
            None => Err(crate::RuntimeDeviceCapacityError::PartitionSumOverflow {
                weights: weights.bytes(),
                activations: activations.bytes(),
            }),
        }
    }

    #[must_use]
    pub const fn weights(self) -> DeviceStoreCapacity {
        self.weights
    }

    #[must_use]
    pub const fn activations(self) -> ActivationStoreCapacity {
        self.activations
    }

    #[must_use]
    pub const fn total_bytes(self) -> u64 {
        self.total_bytes
    }
}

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

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ActivationEvictionOutcome {
    activation: ActivationId,
    bytes: u64,
}

impl ActivationEvictionOutcome {
    #[must_use]
    pub const fn activation(self) -> ActivationId {
        self.activation
    }

    #[must_use]
    pub const fn bytes(self) -> u64 {
        self.bytes
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HostEvictionOutcome {
    group: WeightGroupId,
    bytes: u64,
}

impl HostEvictionOutcome {
    #[must_use]
    pub const fn group(self) -> WeightGroupId {
        self.group
    }

    #[must_use]
    pub const fn bytes(self) -> u64 {
        self.bytes
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DeviceEvictionOutcome {
    group: WeightGroupId,
    bytes: u64,
}

impl DeviceEvictionOutcome {
    #[must_use]
    pub const fn group(self) -> WeightGroupId {
        self.group
    }

    #[must_use]
    pub const fn bytes(self) -> u64 {
        self.bytes
    }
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
    checkpoint: CheckpointIndex,
    residency: ResidencyManager,
    host_store: HostStore,
    device_store: DeviceStore<B::Allocation>,
    activation_store: DeviceActivationStore<B::Allocation>,
    device_memory: B,
    expected_groups: BTreeMap<WeightGroupId, ExpectedWeightGroup>,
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
        Ok(Self {
            plan,
            checkpoint,
            residency,
            host_store: HostStore::new(host_store_capacity),
            device_store: DeviceStore::new(device_capacity.weights(), device_id),
            activation_store: DeviceActivationStore::new(device_capacity.activations(), device_id),
            device_memory,
            expected_groups,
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

    pub fn evict_activation(
        &mut self,
        activation: ActivationId,
    ) -> Result<ActivationEvictionOutcome, RuntimeError> {
        let removed = match self.activation_store.remove(activation) {
            Ok(value) => value,
            Err(source) => return Err(RuntimeError::ActivationStore { activation, source }),
        };
        let bytes = removed
            .allocations()
            .iter()
            .fold(0_u64, |total, allocation| {
                total.saturating_add(allocation.byte_len())
            });
        let mut allocations = removed.into_allocations();
        let mut failures = ReleaseFailures::none();
        release_activation_allocations(&mut self.device_memory, &mut allocations, &mut failures);
        let uncertain_bytes = failures.uncertain_bytes();
        drop(allocations);
        let store_failure = if uncertain_bytes != 0 {
            match self.activation_store.quarantine_bytes(uncertain_bytes) {
                Ok(()) => {
                    atlas_utils::warn!(
                        activation_id = activation.value(),
                        quarantined_bytes = uncertain_bytes,
                        total_quarantined_bytes = self.activation_store.quarantined_bytes(),
                        backend_kind = self.device_memory.device().backend().name(),
                        device_ordinal = self.device_memory.device().ordinal(),
                        release = "uncertain",
                        phase = "eviction",
                        result = "failed",
                        "withheld activation capacity after eviction release failure"
                    );
                    None
                }
                Err(source) => Some(source),
            }
        } else {
            None
        };
        match (failures.into_primary(), store_failure) {
            (Some((source, additional_failures)), Some(store)) => {
                Err(RuntimeError::ActivationCleanup {
                    activation,
                    primary: Box::new(RuntimeError::ActivationRelease {
                        activation,
                        additional_failures,
                        source,
                    }),
                    release: None,
                    additional_release_failures: 0,
                    store: Some(Box::new(store)),
                    additional_store_failures: 0,
                })
            }
            (Some((source, additional_failures)), None) => Err(RuntimeError::ActivationRelease {
                activation,
                additional_failures,
                source,
            }),
            (None, Some(source)) => Err(RuntimeError::ActivationStore { activation, source }),
            (None, None) => Ok(ActivationEvictionOutcome { activation, bytes }),
        }
    }

    fn execute_operation(
        &mut self,
        operation_index: usize,
        input: OperationInput,
        measurements: &mut crate::observability::ExecutionMeasurements,
    ) -> Result<SchedulerActionOutcome, RuntimeError>
    where
        B: EmbeddingExecutionBackend,
    {
        let started = Instant::now();
        let execution = input.execution();
        let token = execution.token_id();
        let operation = match self.plan.operations().get(operation_index) {
            Some(value) => value,
            None => {
                return Err(RuntimeError::Scheduler(
                    crate::SchedulerError::UnknownOperation { operation_index },
                ));
            }
        };
        if operation.kind() != &OperationKind::Embedding {
            return Err(RuntimeError::UnsupportedOperation {
                operation: operation_index,
                kind: operation.kind().clone(),
            });
        }
        if !matches!(input, OperationInput::Token { .. }) {
            return Err(RuntimeError::Scheduler(
                crate::SchedulerError::InappropriateOperationInput {
                    operation: operation_index,
                    kind: operation.kind().clone(),
                    input,
                },
            ));
        }
        if operation.routed_weight_groups().is_some() {
            return Err(RuntimeError::EmbeddingRoutedGroups {
                operation: operation_index,
            });
        }
        let groups: Vec<WeightGroupId> = operation.required_weight_groups().collect();
        if groups.len() != 1 {
            return Err(RuntimeError::EmbeddingGroupCount {
                operation: operation_index,
                actual: groups.len(),
            });
        }
        let group = groups[0];
        let expected = match self.expected_groups.get(&group) {
            Some(value) => value,
            None => return Err(RuntimeError::UnknownWeightGroup { group }),
        };
        if expected.kind != WeightGroupKind::Embedding {
            return Err(RuntimeError::EmbeddingGroupKind {
                operation: operation_index,
                group,
                actual: expected.kind.clone(),
            });
        }
        if expected.tensors.len() != 1 {
            return Err(RuntimeError::EmbeddingTensorCount {
                group,
                actual: expected.tensors.len(),
            });
        }
        let tensor = &expected.tensors[0];
        if tensor.role != TensorRole::Weight {
            return Err(RuntimeError::EmbeddingTensorRole {
                tensor: tensor.id,
                actual: tensor.role,
            });
        }
        if tensor.shape.len() != 2 {
            return Err(RuntimeError::EmbeddingTensorRank {
                tensor: tensor.id,
                actual: tensor.shape.len(),
            });
        }
        let stored_element_bytes = match tensor.stored_dtype {
            StoredDType::F32 => 4_u64,
            StoredDType::Bf16 => 2_u64,
            actual => {
                return Err(RuntimeError::EmbeddingTensorDType {
                    tensor: tensor.id,
                    actual,
                });
            }
        };
        let expected_weight_bytes = match tensor.shape[0]
            .checked_mul(tensor.shape[1])
            .and_then(|elements| elements.checked_mul(stored_element_bytes))
        {
            Some(value) => value,
            None => return Err(RuntimeError::EmbeddingByteOverflow { tensor: tensor.id }),
        };
        if expected_weight_bytes != tensor.byte_len {
            return Err(RuntimeError::EmbeddingByteMismatch {
                tensor: tensor.id,
                expected: expected_weight_bytes,
                actual: tensor.byte_len,
            });
        }
        if token.value() >= tensor.shape[0] {
            return Err(RuntimeError::EmbeddingTokenOutOfBounds {
                token,
                vocabulary: tensor.shape[0],
            });
        }
        let state = match self.residency.state(group) {
            Some(value) => value,
            None => return Err(RuntimeError::UnknownWeightGroup { group }),
        };
        let stored_group = match (state.device(), self.device_store.group(group)) {
            (TierState::Resident, Some(value)) => value,
            (TierState::Resident, None) | (TierState::Absent, Some(_)) => {
                return Err(RuntimeError::DeviceStoreResidencyMismatch {
                    group,
                    device: state.device(),
                    store_present: self.device_store.group(group).is_some(),
                });
            }
            (device, _) => return Err(RuntimeError::DeviceStateNotReady { group, device }),
        };
        match self.device_store.validate_complete_group(
            group,
            &expected.tensor_ids,
            expected.byte_len,
        ) {
            Ok(()) => {}
            Err(source) => {
                return Err(RuntimeError::DeviceStoreContentsMismatch {
                    group,
                    device: TierState::Resident,
                    source,
                });
            }
        }
        let stored_tensor = match stored_group.tensor(tensor.id) {
            Some(value) => value,
            None => {
                return Err(RuntimeError::DeviceStoreContentsMismatch {
                    group,
                    device: TierState::Resident,
                    source: DeviceStoreError::MembershipMismatch {
                        group,
                        expected: 1,
                        actual: 0,
                    },
                });
            }
        };
        if stored_tensor.role() != TensorRole::Weight {
            return Err(RuntimeError::EmbeddingTensorRole {
                tensor: tensor.id,
                actual: stored_tensor.role(),
            });
        }
        if stored_tensor.stored_dtype() != tensor.stored_dtype
            || stored_tensor.shape() != tensor.shape
            || stored_tensor.byte_len() != tensor.byte_len
            || stored_tensor.device_id() != self.device_memory.device().id()
        {
            return Err(RuntimeError::DeviceStoreContentsMismatch {
                group,
                device: TierState::Resident,
                source: DeviceStoreError::TensorByteMismatch {
                    group,
                    expected: tensor.byte_len,
                    actual: stored_tensor.byte_len(),
                },
            });
        }
        let hidden_size = tensor.shape[1];
        let streams = u64::from(self.plan.residual_streams().get());
        let row_bytes = match hidden_size.checked_mul(4) {
            Some(value) => value,
            None => return Err(RuntimeError::ActivationByteOverflow { tensor: tensor.id }),
        };
        let output_bytes = match row_bytes.checked_mul(streams) {
            Some(value) => value,
            None => return Err(RuntimeError::ActivationByteOverflow { tensor: tensor.id }),
        };
        let activation = match self.activation_store.reserve(output_bytes) {
            Ok(value) => value,
            Err(ActivationStoreError::CapacityExceeded { .. }) => {
                atlas_utils::warn!(
                    execution_trace_id = execution.execution_trace_id().value(),
                    token_position = execution.token_position().value(),
                    operation_index,
                    token_id = token.value(),
                    group_id = group.value(),
                    tensor_id = tensor.id.value(),
                    backend_kind = self.device_memory.device().backend().name(),
                    device_ordinal = self.device_memory.device().ordinal(),
                    requested_bytes = output_bytes,
                    available_bytes = self.activation_store.available_bytes(),
                    phase = "reserve",
                    result = "refused",
                    "embedding activation capacity refused"
                );
                return Err(RuntimeError::InsufficientActivationCapacity {
                    required: output_bytes,
                    available: self.activation_store.available_bytes(),
                });
            }
            Err(source) => {
                return Err(RuntimeError::ActivationStore {
                    activation: ActivationId::new(0),
                    source,
                });
            }
        };
        let output = match self.device_memory.allocate_device_bytes(output_bytes) {
            Ok(value) => value,
            Err(source) => {
                atlas_utils::error!(
                    execution_trace_id = execution.execution_trace_id().value(),
                    token_position = execution.token_position().value(),
                    operation_index,
                    token_id = token.value(),
                    activation_id = activation.value(),
                    group_id = group.value(),
                    tensor_id = tensor.id.value(),
                    backend_kind = self.device_memory.device().backend().name(),
                    device_ordinal = self.device_memory.device().ordinal(),
                    output_bytes,
                    phase = "allocate",
                    result = "failed",
                    error = %source,
                    "embedding activation allocation failed"
                );
                let primary = RuntimeError::ActivationAllocation { activation, source };
                return Err(cancel_activation_reservation(
                    &mut self.activation_store,
                    activation,
                    primary,
                ));
            }
        };
        let device_id = self.device_memory.device().id();
        let mut staged = StagedDeviceActivation::new(
            activation,
            StoredDType::F32,
            vec![streams, hidden_size],
            output_bytes,
            device_id,
            DeviceActivationSpan::new(0, 0, output_bytes),
        );
        let output_index = staged.push_allocation(output, output_bytes);
        let weight_span = *stored_tensor.span();
        let weight_allocation = match stored_group
            .allocations()
            .get(weight_span.allocation_index())
        {
            Some(value) => value.allocation(),
            None => {
                let primary = RuntimeError::DeviceStoreContentsMismatch {
                    group,
                    device: TierState::Resident,
                    source: DeviceStoreError::MissingAllocation {
                        group,
                        tensor: tensor.id,
                        allocation_index: weight_span.allocation_index(),
                    },
                };
                return Err(cleanup_staged_activation(
                    &mut self.activation_store,
                    &mut self.device_memory,
                    activation,
                    staged,
                    primary,
                    execution,
                    operation_index,
                ));
            }
        };
        atlas_utils::info!(
            execution_trace_id = execution.execution_trace_id().value(),
            token_position = execution.token_position().value(),
            operation_index,
            token_id = token.value(),
            group_id = group.value(),
            tensor_id = tensor.id.value(),
            backend_kind = self.device_memory.device().backend().name(),
            device_ordinal = self.device_memory.device().ordinal(),
            weight_dtype = ?tensor.stored_dtype,
            output_dtype = ?StoredDType::F32,
            vocabulary = tensor.shape[0],
            hidden_size,
            streams,
            output_bytes,
            phase = "execute",
            "executing embedding lookup"
        );
        // One existing single-row embedding execution per residual stream, each
        // into its own sub-span of the single output allocation. A plan with
        // one stream performs exactly one execution into the whole allocation.
        for stream_row in 0..streams {
            let weight_view = match DeviceAllocationView::new(
                weight_allocation,
                weight_span.offset(),
                weight_span.length(),
            ) {
                Ok(value) => value,
                Err(source) => {
                    let primary = RuntimeError::EmbeddingExecution {
                        operation: operation_index,
                        token,
                        activation,
                        source,
                    };
                    return Err(cleanup_staged_activation(
                        &mut self.activation_store,
                        &mut self.device_memory,
                        activation,
                        staged,
                        primary,
                        execution,
                        operation_index,
                    ));
                }
            };
            let output_allocation = match staged.allocation_mut(output_index) {
                Some(value) => value,
                None => {
                    let primary = RuntimeError::ActivationStore {
                        activation,
                        source: ActivationStoreError::MissingAllocation {
                            index: output_index,
                        },
                    };
                    return Err(cleanup_staged_activation(
                        &mut self.activation_store,
                        &mut self.device_memory,
                        activation,
                        staged,
                        primary,
                        execution,
                        operation_index,
                    ));
                }
            };
            // Saturation cannot be reached (`output_bytes` was checked above);
            // if it ever were, the span check below fails with a typed error.
            let row_offset = stream_row.saturating_mul(row_bytes);
            let output_view =
                match DeviceAllocationViewMut::new(output_allocation, row_offset, row_bytes) {
                    Ok(value) => value,
                    Err(source) => {
                        let primary = RuntimeError::EmbeddingExecution {
                            operation: operation_index,
                            token,
                            activation,
                            source,
                        };
                        return Err(cleanup_staged_activation(
                            &mut self.activation_store,
                            &mut self.device_memory,
                            activation,
                            staged,
                            primary,
                            execution,
                            operation_index,
                        ));
                    }
                };
            let execution_started = Instant::now();
            let result = self.device_memory.execute_embedding_to_f32(
                weight_view,
                &tensor.shape,
                tensor.stored_dtype,
                token,
                output_view,
            );
            crate::observability::add_time(
                &mut measurements.execution_nanoseconds,
                execution_started.elapsed().as_nanos(),
                &mut measurements.measurement_saturated,
            );
            match result {
                Ok(()) => {}
                Err(source) => {
                    atlas_utils::error!(
                        execution_trace_id = execution.execution_trace_id().value(),
                        token_position = execution.token_position().value(),
                        operation_index,
                        token_id = token.value(),
                        activation_id = activation.value(),
                        group_id = group.value(),
                        tensor_id = tensor.id.value(),
                        backend_kind = self.device_memory.device().backend().name(),
                        device_ordinal = self.device_memory.device().ordinal(),
                        weight_dtype = ?tensor.stored_dtype,
                        output_dtype = ?StoredDType::F32,
                        vocabulary = tensor.shape[0],
                        hidden_size,
                        streams,
                        stream_row,
                        output_bytes,
                        phase = "execute",
                        result = "failed",
                        error = %source,
                        "embedding execution failed"
                    );
                    let primary = RuntimeError::EmbeddingExecution {
                        operation: operation_index,
                        token,
                        activation,
                        source,
                    };
                    return Err(cleanup_staged_activation(
                        &mut self.activation_store,
                        &mut self.device_memory,
                        activation,
                        staged,
                        primary,
                        execution,
                        operation_index,
                    ));
                }
            }
        }
        let synchronization_started = Instant::now();
        let result = self.device_memory.synchronize_embedding_execution();
        crate::observability::add_time(
            &mut measurements.synchronization_nanoseconds,
            synchronization_started.elapsed().as_nanos(),
            &mut measurements.measurement_saturated,
        );
        match result {
            Ok(()) => {}
            Err(source) => {
                atlas_utils::error!(
                    execution_trace_id = execution.execution_trace_id().value(),
                    token_position = execution.token_position().value(),
                    operation_index,
                    token_id = token.value(),
                    activation_id = activation.value(),
                    group_id = group.value(),
                    tensor_id = tensor.id.value(),
                    backend_kind = self.device_memory.device().backend().name(),
                    device_ordinal = self.device_memory.device().ordinal(),
                    weight_dtype = ?tensor.stored_dtype,
                    output_dtype = ?StoredDType::F32,
                    vocabulary = tensor.shape[0],
                    hidden_size,
                    output_bytes,
                    phase = "synchronize",
                    result = "failed",
                    error = %source,
                    "embedding execution synchronization failed"
                );
                let primary = RuntimeError::EmbeddingSynchronize {
                    operation: operation_index,
                    activation,
                    source,
                };
                return Err(cleanup_staged_activation(
                    &mut self.activation_store,
                    &mut self.device_memory,
                    activation,
                    staged,
                    primary,
                    execution,
                    operation_index,
                ));
            }
        }
        match self.activation_store.commit(activation, staged) {
            Ok(()) => {}
            Err(failure) => {
                let (source, recovered) = failure.into_parts();
                atlas_utils::error!(
                    execution_trace_id = execution.execution_trace_id().value(),
                    token_position = execution.token_position().value(),
                    operation_index,
                    token_id = token.value(),
                    activation_id = activation.value(),
                    group_id = group.value(),
                    tensor_id = tensor.id.value(),
                    backend_kind = self.device_memory.device().backend().name(),
                    device_ordinal = self.device_memory.device().ordinal(),
                    output_dtype = ?StoredDType::F32,
                    hidden_size,
                    output_bytes,
                    phase = "commit",
                    result = "failed",
                    error = %source,
                    "embedding activation publication failed"
                );
                let primary = RuntimeError::ActivationStore { activation, source };
                return Err(cleanup_staged_activation(
                    &mut self.activation_store,
                    &mut self.device_memory,
                    activation,
                    recovered,
                    primary,
                    execution,
                    operation_index,
                ));
            }
        }
        atlas_utils::info!(
                    execution_trace_id = execution.execution_trace_id().value(),
                    token_position = execution.token_position().value(),
            operation_index,
            token_id = token.value(),
            activation_id = activation.value(),
            group_id = group.value(),
            tensor_id = tensor.id.value(),
            backend_kind = self.device_memory.device().backend().name(),
            device_ordinal = self.device_memory.device().ordinal(),
            output_dtype = ?StoredDType::F32,
            hidden_size,
            output_bytes,
            phase = "commit",
            result = "completed",
            elapsed_microseconds = elapsed_microseconds(started),
            "published embedding activation"
        );
        Ok(SchedulerActionOutcome::Executed {
            operation_index,
            activation,
            logical_dtype: StoredDType::F32,
            shape: [streams, hidden_size],
            byte_len: output_bytes,
        })
    }

    pub fn evict_host_group(
        &mut self,
        group: WeightGroupId,
    ) -> Result<HostEvictionOutcome, RuntimeError> {
        let expected = match self.expected_groups.get(&group) {
            Some(value) => value,
            None => return Err(RuntimeError::UnknownWeightGroup { group }),
        };
        let state = match self.residency.state(group) {
            Some(value) => value,
            None => return Err(RuntimeError::UnknownWeightGroup { group }),
        };
        match state.host() {
            TierState::Resident => {}
            TierState::Absent if self.host_store.group(group).is_some() => {
                return Err(RuntimeError::HostStoreResidencyMismatch {
                    group,
                    host: TierState::Absent,
                    store_present: true,
                });
            }
            host => return Err(RuntimeError::HostStateNotReady { group, host }),
        }
        match self
            .residency
            .apply(group, ResidencyTransition::BeginHostEviction)
        {
            Ok(()) => {}
            Err(source) => return Err(RuntimeError::Residency(source)),
        }
        atlas_utils::info!(
            group_id = group.value(),
            bytes = expected.byte_len,
            "starting host weight-group eviction"
        );
        let removed = match self.host_store.remove_complete_group(
            group,
            &expected.tensor_ids,
            expected.byte_len,
        ) {
            Ok(value) => value,
            Err(source) => {
                let primary = RuntimeError::HostStore { group, source };
                return Err(fail_host_eviction(&mut self.residency, group, primary));
            }
        };
        match self
            .residency
            .apply(group, ResidencyTransition::CompleteHostEviction)
        {
            Ok(()) => {
                atlas_utils::info!(
                    group_id = group.value(),
                    evicted_bytes = removed.byte_len(),
                    resident_bytes = self.host_store.resident_bytes(),
                    "completed host weight-group eviction"
                );
                Ok(HostEvictionOutcome {
                    group,
                    bytes: removed.byte_len(),
                })
            }
            Err(source) => {
                let primary = RuntimeError::Residency(source);
                Err(fail_host_eviction(&mut self.residency, group, primary))
            }
        }
    }

    pub fn evict_device_group(
        &mut self,
        group: WeightGroupId,
    ) -> Result<DeviceEvictionOutcome, RuntimeError> {
        let started = Instant::now();
        let backend_kind = self.device_memory.device().backend().name();
        let device_ordinal = self.device_memory.device().ordinal();
        let expected = match self.expected_groups.get(&group) {
            Some(value) => value,
            None => return Err(RuntimeError::UnknownWeightGroup { group }),
        };
        let state = match self.residency.state(group) {
            Some(value) => value,
            None => return Err(RuntimeError::UnknownWeightGroup { group }),
        };
        match state.device() {
            TierState::Resident => {}
            TierState::Absent if self.device_store.group(group).is_some() => {
                return Err(RuntimeError::DeviceStoreResidencyMismatch {
                    group,
                    device: TierState::Absent,
                    store_present: true,
                });
            }
            device => return Err(RuntimeError::DeviceStateNotReady { group, device }),
        }
        match self
            .residency
            .apply(group, ResidencyTransition::BeginDeviceEviction)
        {
            Ok(()) => {}
            Err(source) => return Err(RuntimeError::Residency(source)),
        }
        atlas_utils::info!(
            group_id = group.value(),
            bytes = expected.byte_len,
            "starting device weight-group eviction"
        );
        let removed = match self.device_store.remove_complete_group(
            group,
            &expected.tensor_ids,
            expected.byte_len,
        ) {
            Ok(value) => value,
            Err(source) => {
                let primary = RuntimeError::DeviceStore { group, source };
                return Err(fail_device_eviction(&mut self.residency, group, primary));
            }
        };
        let evicted_bytes = removed.allocation_bytes();
        let mut allocations = removed.into_allocations();
        let mut failures = ReleaseFailures::none();
        release_all(&mut self.device_memory, &mut allocations, &mut failures);
        // Any allocation whose explicit release failed is still live here and
        // receives exactly one Drop fallback as this vector is dropped.
        let uncertain_bytes = failures.uncertain_bytes();
        drop(allocations);
        // `remove_complete_group` already returned these bytes to the pool. Any
        // whose release did not confirm must be withheld again immediately.
        let quarantine_failure =
            quarantine_uncertain_bytes(&mut self.device_store, group, uncertain_bytes);
        if let Some((source, additional)) = failures.into_primary() {
            let primary = RuntimeError::DeviceRelease {
                group,
                additional_failures: additional,
                source,
            };
            let failed = fail_device_eviction(&mut self.residency, group, primary);
            return Err(match quarantine_failure {
                Some(store) => RuntimeError::DeviceCleanup {
                    group,
                    detail: Box::new(DeviceCleanupFailure::new(
                        Box::new(failed),
                        None,
                        0,
                        Some(store),
                        None,
                    )),
                },
                None => failed,
            });
        }
        match self
            .residency
            .apply(group, ResidencyTransition::CompleteDeviceEviction)
        {
            Ok(()) => {
                atlas_utils::info!(
                    group_id = group.value(),
                    evicted_bytes = evicted_bytes,
                    resident_bytes = self.device_store.resident_bytes(),
                    backend_kind = backend_kind,
                    device_ordinal = device_ordinal,
                    elapsed_microseconds = elapsed_microseconds(started),
                    "completed device weight-group eviction"
                );
                Ok(DeviceEvictionOutcome {
                    group,
                    bytes: evicted_bytes,
                })
            }
            Err(source) => {
                let primary = RuntimeError::Residency(source);
                Err(fail_device_eviction(&mut self.residency, group, primary))
            }
        }
    }

    pub fn recover_host_group(&mut self, group: WeightGroupId) -> Result<(), RuntimeError> {
        if !self.expected_groups.contains_key(&group) {
            return Err(RuntimeError::UnknownWeightGroup { group });
        }
        let state = match self.residency.state(group) {
            Some(value) => value,
            None => return Err(RuntimeError::UnknownWeightGroup { group }),
        };
        let store_present = self.host_store.group(group).is_some();
        let reservation_group = self.host_store.reservation_group();
        if store_present || reservation_group.is_some() {
            return Err(RuntimeError::HostRecoveryStoreMismatch {
                group,
                store_present,
                reservation_group,
            });
        }
        if !matches!(state.host(), TierState::Failed(_)) {
            return Err(RuntimeError::HostStateNotReady {
                group,
                host: state.host(),
            });
        }
        match self
            .residency
            .apply(group, ResidencyTransition::RecoverHost)
        {
            Ok(()) => Ok(()),
            Err(source) => Err(RuntimeError::Residency(source)),
        }
    }

    /// Returns a failed device tier to `Absent` so it may be retried.
    ///
    /// Recovery is deliberately guarded rather than automatic: it refuses to
    /// run while the store still owns buffers or a reservation is active,
    /// because that would hide a real ownership leak behind a state reset.
    pub fn recover_device_group(&mut self, group: WeightGroupId) -> Result<(), RuntimeError> {
        if !self.expected_groups.contains_key(&group) {
            return Err(RuntimeError::UnknownWeightGroup { group });
        }
        let state = match self.residency.state(group) {
            Some(value) => value,
            None => return Err(RuntimeError::UnknownWeightGroup { group }),
        };
        let store_present = self.device_store.group(group).is_some();
        let reservation_group = self.device_store.reservation_group();
        if store_present || reservation_group.is_some() {
            return Err(RuntimeError::DeviceRecoveryStoreMismatch {
                group,
                store_present,
                reservation_group,
            });
        }
        if !matches!(state.device(), TierState::Failed(_)) {
            return Err(RuntimeError::DeviceStateNotReady {
                group,
                device: state.device(),
            });
        }
        match self
            .residency
            .apply(group, ResidencyTransition::RecoverDevice)
        {
            Ok(()) => Ok(()),
            Err(source) => Err(RuntimeError::Residency(source)),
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

    fn ensure_host_group(
        &mut self,
        group: WeightGroupId,
        operation_index: usize,
        execution: atlas_core::ExecutionContext,
    ) -> Result<SchedulerActionOutcome, RuntimeError> {
        self.ensure_host_group_measured(
            group,
            operation_index,
            execution,
            &mut crate::PreparationMeasurements::default(),
        )
    }
    fn ensure_host_group_measured(
        &mut self,
        group: WeightGroupId,
        operation_index: usize,
        execution: atlas_core::ExecutionContext,
        measurements: &mut crate::PreparationMeasurements,
    ) -> Result<SchedulerActionOutcome, RuntimeError> {
        let expected = match self.expected_groups.get(&group) {
            Some(value) => value,
            None => return Err(RuntimeError::UnknownWeightGroup { group }),
        };
        let state = match self.residency.state(group) {
            Some(value) => value,
            None => return Err(RuntimeError::UnknownWeightGroup { group }),
        };
        let store_present = self.host_store.group(group).is_some();
        match (state.host(), store_present) {
            (TierState::Resident, true) => {
                match self.host_store.validate_complete_group(
                    group,
                    &expected.tensor_ids,
                    expected.byte_len,
                ) {
                    Ok(()) => {}
                    Err(source) => {
                        return Err(RuntimeError::HostStoreContentsMismatch {
                            group,
                            host: TierState::Resident,
                            source,
                        });
                    }
                }
                atlas_utils::info!(
                    execution_trace_id = execution.execution_trace_id().value(),
                    token_position = execution.token_position().value(),
                    token_id = execution.token_id().value(),
                    operation_index,
                    group_id = group.value(),
                    bytes = expected.byte_len,
                    cache_result = "hit",
                    "host weight-group cache hit"
                );
                return Ok(SchedulerActionOutcome::HostCacheHit {
                    group,
                    bytes: expected.byte_len,
                });
            }
            (TierState::Resident, false) | (TierState::Absent, true) => {
                return Err(RuntimeError::HostStoreResidencyMismatch {
                    group,
                    host: state.host(),
                    store_present,
                });
            }
            (TierState::Absent, false) => {}
            (host, _) => return Err(RuntimeError::HostStateNotReady { group, host }),
        }
        atlas_utils::info!(
            execution_trace_id = execution.execution_trace_id().value(),
            token_position = execution.token_position().value(),
            token_id = execution.token_id().value(),
            operation_index,
            group_id = group.value(),
            bytes = expected.byte_len,
            tensor_count = expected.tensors.len(),
            available_bytes = self.host_store.available_bytes(),
            cache_result = "miss",
            "host weight-group cache miss"
        );
        match self.host_store.reserve_group(group, expected.byte_len) {
            Ok(()) => {}
            Err(crate::HostStoreError::CapacityExceeded { .. }) => {
                return Err(RuntimeError::InsufficientHostCapacity {
                    group,
                    required: expected.byte_len,
                    available: self.host_store.available_bytes(),
                });
            }
            Err(source) => {
                return Err(RuntimeError::HostStore { group, source });
            }
        }
        match self
            .residency
            .apply(group, ResidencyTransition::BeginHostLoad)
        {
            Ok(()) => {}
            Err(source) => {
                return Err(cancel_host_reservation_after_begin_failure(
                    &mut self.host_store,
                    group,
                    source,
                ));
            }
        }
        atlas_utils::info!(
            execution_trace_id = execution.execution_trace_id().value(),
            token_position = execution.token_position().value(),
            token_id = execution.token_id().value(),
            operation_index,
            group_id = group.value(),
            bytes = expected.byte_len,
            tensor_count = expected.tensors.len(),
            "starting host weight-group load"
        );
        let mut buffers = Vec::with_capacity(expected.tensors.len());
        for tensor in &expected.tensors {
            atlas_utils::debug!(
                execution_trace_id = execution.execution_trace_id().value(),
                token_position = execution.token_position().value(),
                token_id = execution.token_id().value(),
                operation_index,
                group_id = group.value(),
                tensor_id = tensor.id.value(),
                tensor = tensor.logical_name,
                requested_bytes = tensor.byte_len,
                "loading host tensor payload"
            );
            crate::observability::add(
                &mut measurements.checkpoint_bytes_attempted,
                tensor.byte_len,
                &mut measurements.measurement_saturated,
            );
            let payload = match self
                .checkpoint
                .read_tensor_payload_exact(&tensor.logical_name, tensor.byte_len)
            {
                Ok(value) => value,
                Err(source) => {
                    match &source {
                        atlas_checkpoint::CheckpointError::PayloadRead { read, .. }
                        | atlas_checkpoint::CheckpointError::PayloadShortRead { read, .. } => {
                            crate::observability::add(
                                &mut measurements.checkpoint_bytes,
                                *read,
                                &mut measurements.measurement_saturated,
                            )
                        }
                        _ => {}
                    }
                    let primary = RuntimeError::Checkpoint {
                        group,
                        tensor: tensor.id,
                        source,
                    };
                    return Err(fail_host_load(
                        &mut self.host_store,
                        &mut self.residency,
                        group,
                        true,
                        primary,
                    ));
                }
            };
            crate::observability::add(
                &mut measurements.checkpoint_bytes,
                payload.byte_len(),
                &mut measurements.measurement_saturated,
            );
            atlas_utils::debug!(
                execution_trace_id = execution.execution_trace_id().value(),
                token_position = execution.token_position().value(),
                token_id = execution.token_id().value(),
                operation_index,
                group_id = group.value(),
                tensor_id = tensor.id.value(),
                tensor = tensor.logical_name,
                retained_shard_id = payload.shard_id().value(),
                requested_bytes = tensor.byte_len,
                payload_read_bytes = payload.byte_len(),
                "loaded host tensor payload"
            );
            buffers.push(HostTensorBuffer::new(tensor.id, payload));
        }
        match self
            .host_store
            .commit_group(group, &expected.tensor_ids, expected.byte_len, buffers)
        {
            Ok(()) => {}
            Err(source) => {
                let primary = RuntimeError::HostStore { group, source };
                return Err(fail_host_load(
                    &mut self.host_store,
                    &mut self.residency,
                    group,
                    true,
                    primary,
                ));
            }
        }
        match self.host_store.validate_complete_group(
            group,
            &expected.tensor_ids,
            expected.byte_len,
        ) {
            Ok(()) => {}
            Err(source) => {
                let primary = RuntimeError::HostStore { group, source };
                return Err(fail_committed_host_load(
                    &mut self.host_store,
                    &mut self.residency,
                    group,
                    primary,
                ));
            }
        }
        match self
            .residency
            .apply(group, ResidencyTransition::CompleteHostLoad)
        {
            Ok(()) => {
                atlas_utils::info!(
                    execution_trace_id = execution.execution_trace_id().value(),
                    token_position = execution.token_position().value(),
                    token_id = execution.token_id().value(),
                    operation_index,
                    group_id = group.value(),
                    loaded_bytes = expected.byte_len,
                    resident_bytes = self.host_store.resident_bytes(),
                    "completed host weight-group load"
                );
                Ok(SchedulerActionOutcome::HostLoaded {
                    group,
                    bytes: expected.byte_len,
                })
            }
            Err(source) => {
                let primary = RuntimeError::Residency(source);
                Err(fail_committed_host_load(
                    &mut self.host_store,
                    &mut self.residency,
                    group,
                    primary,
                ))
            }
        }
    }

    /// Stages a complete host-resident weight group onto the device.
    ///
    /// Preflight runs in a fixed order so that device capacity pressure never
    /// touches residency state or the backend: device agreement, validated
    /// cache hit, host agreement, complete host source, capacity reservation,
    /// and only then `BeginDeviceTransfer`.
    fn ensure_device_group(
        &mut self,
        group: WeightGroupId,
        operation_index: usize,
        execution: atlas_core::ExecutionContext,
    ) -> Result<SchedulerActionOutcome, RuntimeError> {
        self.ensure_device_group_measured(
            group,
            operation_index,
            execution,
            &mut crate::PreparationMeasurements::default(),
        )
    }
    fn ensure_device_group_measured(
        &mut self,
        group: WeightGroupId,
        operation_index: usize,
        execution: atlas_core::ExecutionContext,
        measurements: &mut crate::PreparationMeasurements,
    ) -> Result<SchedulerActionOutcome, RuntimeError> {
        let started = Instant::now();
        let backend_kind = self.device_memory.device().backend().name();
        let device_ordinal = self.device_memory.device().ordinal();
        let expected = match self.expected_groups.get(&group) {
            Some(value) => value,
            None => return Err(RuntimeError::UnknownWeightGroup { group }),
        };
        let state = match self.residency.state(group) {
            Some(value) => value,
            None => return Err(RuntimeError::UnknownWeightGroup { group }),
        };
        let device_present = self.device_store.group(group).is_some();
        match (state.device(), device_present) {
            (TierState::Resident, true) => {
                match self.device_store.validate_complete_group(
                    group,
                    &expected.tensor_ids,
                    expected.byte_len,
                ) {
                    Ok(()) => {}
                    Err(source) => {
                        return Err(RuntimeError::DeviceStoreContentsMismatch {
                            group,
                            device: TierState::Resident,
                            source,
                        });
                    }
                }
                atlas_utils::info!(
                    execution_trace_id = execution.execution_trace_id().value(),
                    token_position = execution.token_position().value(),
                    token_id = execution.token_id().value(),
                    operation_index,
                    group_id = group.value(),
                    transferred_bytes = 0_u64,
                    resident_bytes = self.device_store.resident_bytes(),
                    cache_result = "hit",
                    capacity_result = "accepted",
                    backend_kind = backend_kind,
                    device_ordinal = device_ordinal,
                    transfer_result = "completed",
                    elapsed_microseconds = elapsed_microseconds(started),
                    "device weight-group cache hit"
                );
                return Ok(SchedulerActionOutcome::DeviceCacheHit {
                    group,
                    bytes: expected.byte_len,
                });
            }
            (TierState::Resident, false) | (TierState::Absent, true) => {
                return Err(RuntimeError::DeviceStoreResidencyMismatch {
                    group,
                    device: state.device(),
                    store_present: device_present,
                });
            }
            (TierState::Absent, false) => {}
            (device, _) => return Err(RuntimeError::DeviceStateNotReady { group, device }),
        }
        let host_present = self.host_store.group(group).is_some();
        match (state.host(), host_present) {
            (TierState::Resident, true) => {}
            (TierState::Resident, false) | (TierState::Absent, true) => {
                return Err(RuntimeError::HostStoreResidencyMismatch {
                    group,
                    host: state.host(),
                    store_present: host_present,
                });
            }
            (host, _) => return Err(RuntimeError::HostSourceNotReady { group, host }),
        }
        match self.host_store.validate_complete_group(
            group,
            &expected.tensor_ids,
            expected.byte_len,
        ) {
            Ok(()) => {}
            Err(source) => {
                return Err(RuntimeError::HostStoreContentsMismatch {
                    group,
                    host: TierState::Resident,
                    source,
                });
            }
        }
        atlas_utils::info!(
            execution_trace_id = execution.execution_trace_id().value(),
            token_position = execution.token_position().value(),
            token_id = execution.token_id().value(),
            operation_index,
            group_id = group.value(),
            requested_bytes = expected.byte_len,
            tensor_count = expected.tensors.len(),
            available_bytes = self.device_store.available_bytes(),
            cache_result = "miss",
            backend_kind = backend_kind,
            device_ordinal = device_ordinal,
            "device weight-group cache miss"
        );
        // Capacity refusal is ordinary backpressure: it happens before any
        // residency transition and before any backend call, so the device tier
        // stays Absent and the caller may evict and retry.
        match self.device_store.reserve_group(group, expected.byte_len) {
            Ok(()) => {}
            Err(DeviceStoreError::CapacityExceeded { .. }) => {
                atlas_utils::info!(
                    execution_trace_id = execution.execution_trace_id().value(),
                    token_position = execution.token_position().value(),
                    token_id = execution.token_id().value(),
                    operation_index,
                    group_id = group.value(),
                    capacity_result = "refused",
                    requested_bytes = expected.byte_len,
                    available_bytes = self.device_store.available_bytes(),
                    backend_kind = backend_kind,
                    device_ordinal = device_ordinal,
                    elapsed_microseconds = elapsed_microseconds(started),
                    "device weight-group capacity refused"
                );
                return Err(RuntimeError::InsufficientDeviceCapacity {
                    group,
                    required: expected.byte_len,
                    available: self.device_store.available_bytes(),
                });
            }
            Err(source) => return Err(RuntimeError::DeviceStore { group, source }),
        }
        match self
            .residency
            .apply(group, ResidencyTransition::BeginDeviceTransfer)
        {
            Ok(()) => {}
            Err(source) => {
                return Err(cancel_device_reservation_after_begin_failure(
                    &mut self.device_store,
                    group,
                    source,
                ));
            }
        }
        let device_id = self.device_memory.device().id();
        let mut staged = StagedDeviceWeightGroup::new(group);
        for tensor in &expected.tensors {
            let bytes = match self.host_store.tensor(group, tensor.id) {
                Some(value) => value.bytes(),
                None => {
                    let primary = RuntimeError::MissingHostTensor {
                        group,
                        tensor: tensor.id,
                    };
                    return Err(fail_device_staging(
                        &mut self.device_store,
                        &mut self.device_memory,
                        &mut self.residency,
                        group,
                        staged,
                        primary,
                    ));
                }
            };
            let mut allocation = match self.device_memory.allocate_device_bytes(tensor.byte_len) {
                Ok(value) => value,
                Err(source) => {
                    let primary = RuntimeError::DeviceAllocation {
                        group,
                        tensor: tensor.id,
                        source,
                    };
                    return Err(fail_device_staging(
                        &mut self.device_store,
                        &mut self.device_memory,
                        &mut self.residency,
                        group,
                        staged,
                        primary,
                    ));
                }
            };
            crate::observability::add(
                &mut measurements.h2d_bytes_attempted,
                tensor.byte_len,
                &mut measurements.measurement_saturated,
            );
            match self
                .device_memory
                .populate_device_allocation_from_host(&mut allocation, 0, bytes)
            {
                Ok(()) => {}
                Err(source) => {
                    crate::observability::add(
                        &mut measurements.h2d_bytes_uncertain,
                        tensor.byte_len,
                        &mut measurements.measurement_saturated,
                    );
                    let primary = RuntimeError::DeviceTransfer {
                        group,
                        tensor: tensor.id,
                        source,
                    };
                    // Hand the in-flight allocation to staging first so a single
                    // cleanup path owns every allocation this group created.
                    staged.push_allocation(allocation, tensor.byte_len);
                    return Err(fail_device_staging(
                        &mut self.device_store,
                        &mut self.device_memory,
                        &mut self.residency,
                        group,
                        staged,
                        primary,
                    ));
                }
            }
            crate::observability::add(
                &mut measurements.h2d_bytes,
                tensor.byte_len,
                &mut measurements.measurement_saturated,
            );
            // One allocation per tensor is the current staging strategy only.
            // The span is allocation-relative, so a later strategy may place
            // several tensors in one allocation without changing the store.
            let allocation_index = staged.push_allocation(allocation, tensor.byte_len);
            atlas_utils::debug!(
                execution_trace_id = execution.execution_trace_id().value(),
                token_position = execution.token_position().value(),
                token_id = execution.token_id().value(),
                operation_index,
                group_id = group.value(),
                tensor_id = tensor.id.value(),
                tensor = tensor.logical_name,
                transferred_bytes = tensor.byte_len,
                allocation_index = allocation_index,
                allocation_offset = 0_u64,
                backend_kind = backend_kind,
                device_ordinal = device_ordinal,
                "staged device tensor"
            );
            staged.push_tensor(DeviceTensorBuffer {
                tensor_id: tensor.id,
                role: tensor.role,
                logical_name: tensor.logical_name.clone(),
                stored_dtype: tensor.stored_dtype,
                shape: tensor.shape.clone(),
                byte_len: tensor.byte_len,
                device_id,
                span: DeviceAllocationSpan::new(allocation_index, 0, tensor.byte_len),
            });
        }
        let synchronization_started = Instant::now();
        let synchronization_result = self.device_memory.synchronize_device_transfers();
        crate::observability::add_time(
            &mut measurements.synchronization_nanoseconds,
            synchronization_started.elapsed().as_nanos(),
            &mut measurements.measurement_saturated,
        );
        match synchronization_result {
            Ok(()) => {}
            Err(source) => {
                let primary = RuntimeError::DeviceSynchronize { group, source };
                return Err(fail_device_staging(
                    &mut self.device_store,
                    &mut self.device_memory,
                    &mut self.residency,
                    group,
                    staged,
                    primary,
                ));
            }
        }
        match self
            .device_store
            .commit_group(group, &expected.tensor_ids, expected.byte_len, staged)
        {
            Ok(()) => {}
            Err(failure) => {
                let (source, recovered) = failure.into_parts();
                let primary = RuntimeError::DeviceStore { group, source };
                return Err(fail_device_staging(
                    &mut self.device_store,
                    &mut self.device_memory,
                    &mut self.residency,
                    group,
                    recovered,
                    primary,
                ));
            }
        }
        match self.device_store.validate_complete_group(
            group,
            &expected.tensor_ids,
            expected.byte_len,
        ) {
            Ok(()) => {}
            Err(source) => {
                let primary = RuntimeError::DeviceStore { group, source };
                return Err(fail_committed_device_group(
                    &mut self.device_store,
                    &mut self.device_memory,
                    &mut self.residency,
                    group,
                    primary,
                ));
            }
        }
        match self
            .residency
            .apply(group, ResidencyTransition::CompleteDeviceTransfer)
        {
            Ok(()) => {
                atlas_utils::info!(
                    execution_trace_id = execution.execution_trace_id().value(),
                    token_position = execution.token_position().value(),
                    token_id = execution.token_id().value(),
                    operation_index,
                    group_id = group.value(),
                    transferred_bytes = expected.byte_len,
                    resident_bytes = self.device_store.resident_bytes(),
                    cache_result = "miss",
                    capacity_result = "accepted",
                    backend_kind = backend_kind,
                    device_ordinal = device_ordinal,
                    transfer_result = "completed",
                    elapsed_microseconds = elapsed_microseconds(started),
                    "completed device weight-group transfer"
                );
                Ok(SchedulerActionOutcome::DeviceLoaded {
                    group,
                    bytes: expected.byte_len,
                })
            }
            Err(source) => {
                let primary = RuntimeError::Residency(source);
                Err(fail_committed_device_group(
                    &mut self.device_store,
                    &mut self.device_memory,
                    &mut self.residency,
                    group,
                    primary,
                ))
            }
        }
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

impl<B: DeviceMemoryBackend> Drop for Runtime<B> {
    /// Drains activations before weight groups while the backend remains alive.
    ///
    /// Explicit release is attempted for each allocation; a failed release
    /// leaves that allocation live so its own `Drop` fallback runs exactly
    /// once. Nothing here can be propagated, so only genuinely unrecoverable
    /// shutdown cleanup is reported.
    fn drop(&mut self) {
        for activation in self.activation_store.resident_ids() {
            match self.activation_store.remove(activation) {
                Ok(stored) => {
                    let mut allocations = stored.into_allocations();
                    let mut failures = ReleaseFailures::none();
                    release_activation_allocations(
                        &mut self.device_memory,
                        &mut allocations,
                        &mut failures,
                    );
                    let uncertain_bytes = failures.uncertain_bytes();
                    if let Some((error, additional)) = failures.into_primary() {
                        atlas_utils::error!(
                            activation_id = activation.value(),
                            additional_failures = additional,
                            unconfirmed_bytes = uncertain_bytes,
                            release = "uncertain",
                            phase = "shutdown",
                            error = %error,
                            "runtime shutdown could not confirm activation release"
                        );
                    }
                }
                Err(error) => atlas_utils::error!(
                    activation_id = activation.value(),
                    error = %error,
                    "runtime shutdown could not drain a device activation"
                ),
            }
        }
        for group in self.device_store.resident_groups() {
            match self.device_store.remove_group_unchecked(group) {
                Ok(stored) => {
                    let mut allocations = stored.into_allocations();
                    let mut failures = ReleaseFailures::none();
                    release_all(&mut self.device_memory, &mut allocations, &mut failures);
                    let uncertain_bytes = failures.uncertain_bytes();
                    if let Some((error, additional)) = failures.into_primary() {
                        // The Drop fallback below may still succeed, but its
                        // result is not observable, so this is reported as
                        // possibly-leaked rather than as a confirmed leak.
                        atlas_utils::error!(
                            group_id = group.value(),
                            additional_failures = additional,
                            unconfirmed_bytes = uncertain_bytes,
                            error = %error,
                            "runtime shutdown could not confirm release of every device allocation"
                        );
                    }
                }
                Err(error) => atlas_utils::error!(
                    group_id = group.value(),
                    error = %error,
                    "runtime shutdown could not drain a device weight group"
                ),
            }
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

/// Accumulates release failures without abandoning the remaining allocations.
///
/// `uncertain_bytes` totals the allocations whose *explicit* release failed.
/// Their `Drop` fallback may still succeed, but the runtime cannot observe
/// that, so those bytes must be treated as still held by the device.
struct ReleaseFailures {
    first: Option<BackendError>,
    additional: usize,
    uncertain_bytes: u64,
}

impl ReleaseFailures {
    const fn none() -> Self {
        Self {
            first: None,
            additional: 0,
            uncertain_bytes: 0,
        }
    }

    fn record(&mut self, error: BackendError, byte_len: u64) {
        self.uncertain_bytes = self.uncertain_bytes.saturating_add(byte_len);
        match self.first {
            None => self.first = Some(error),
            Some(_) => self.additional = self.additional.saturating_add(1),
        }
    }

    const fn uncertain_bytes(&self) -> u64 {
        self.uncertain_bytes
    }

    fn into_primary(self) -> Option<(BackendError, usize)> {
        match self.first {
            Some(error) => Some((error, self.additional)),
            None => None,
        }
    }
}

/// Accumulates activation-store cleanup failures without replacing an earlier
/// cleanup error with a later reservation-cancellation error.
struct ActivationStoreFailures {
    first: Option<ActivationStoreError>,
    additional: usize,
}

impl ActivationStoreFailures {
    const fn none() -> Self {
        Self {
            first: None,
            additional: 0,
        }
    }

    fn record(&mut self, error: ActivationStoreError) {
        match self.first {
            None => self.first = Some(error),
            Some(_) => self.additional = self.additional.saturating_add(1),
        }
    }

    fn into_primary(self) -> Option<(ActivationStoreError, usize)> {
        match self.first {
            Some(error) => Some((error, self.additional)),
            None => None,
        }
    }
}

fn release_all<B: DeviceMemoryBackend>(
    device_memory: &mut B,
    allocations: &mut [OwnedDeviceAllocation<B::Allocation>],
    failures: &mut ReleaseFailures,
) {
    for owned in allocations.iter_mut() {
        let byte_len = owned.byte_len();
        match device_memory.release_device_allocation(owned.allocation_mut()) {
            Ok(()) => {}
            Err(error) => failures.record(error, byte_len),
        }
    }
}

fn release_activation_allocations<B: DeviceMemoryBackend>(
    device_memory: &mut B,
    allocations: &mut [OwnedActivationAllocation<B::Allocation>],
    failures: &mut ReleaseFailures,
) {
    for owned in allocations.iter_mut() {
        let byte_len = owned.byte_len();
        match device_memory.release_device_allocation(owned.allocation_mut()) {
            Ok(()) => {}
            Err(error) => failures.record(error, byte_len),
        }
    }
}

pub(crate) fn cancel_activation_reservation<A: DeviceAllocation>(
    store: &mut DeviceActivationStore<A>,
    activation: ActivationId,
    primary: RuntimeError,
) -> RuntimeError {
    match store.cancel_reservation(activation) {
        Ok(()) => primary,
        Err(cleanup) => RuntimeError::ActivationCleanup {
            activation,
            primary: Box::new(primary),
            release: None,
            additional_release_failures: 0,
            store: Some(Box::new(cleanup)),
            additional_store_failures: 0,
        },
    }
}

pub(crate) fn cleanup_staged_activation<B: DeviceMemoryBackend>(
    store: &mut DeviceActivationStore<B::Allocation>,
    device_memory: &mut B,
    activation: ActivationId,
    staged: StagedDeviceActivation<B::Allocation>,
    primary: RuntimeError,
    execution: atlas_core::ExecutionContext,
    operation_index: usize,
) -> RuntimeError {
    let mut allocations = staged.into_allocations();
    let mut failures = ReleaseFailures::none();
    release_activation_allocations(device_memory, &mut allocations, &mut failures);
    let uncertain = failures.uncertain_bytes();
    let release = failures.into_primary();
    drop(allocations);
    let mut store_failures = ActivationStoreFailures::none();
    if uncertain != 0 {
        match store.quarantine_bytes(uncertain) {
            Ok(()) => {
                atlas_utils::warn!(
                    activation_id = activation.value(),
                    quarantined_bytes = uncertain,
                    total_quarantined_bytes = store.quarantined_bytes(),
                    backend_kind = device_memory.device().backend().name(),
                    device_ordinal = device_memory.device().ordinal(),
                    release = "uncertain",
                    phase = "cleanup",
                    result = "quarantined",
                    operation_index,
                    execution_trace_id = execution.execution_trace_id().value(),
                    token_id = execution.token_id().value(),
                    token_position = execution.token_position().value(),
                    "withheld activation capacity after release failure"
                );
            }
            Err(error) => store_failures.record(error),
        }
    }
    match store.cancel_reservation(activation) {
        Ok(()) => {}
        Err(error) => store_failures.record(error),
    }
    let store_failure = store_failures.into_primary();
    match (release, store_failure) {
        (None, None) => primary,
        (release, store) => {
            let (release, additional_release_failures) = match release {
                Some((error, additional)) => (Some(Box::new(error)), additional),
                None => (None, 0),
            };
            let (store, additional_store_failures) = match store {
                Some((error, additional)) => (Some(Box::new(error)), additional),
                None => (None, 0),
            };
            RuntimeError::ActivationCleanup {
                activation,
                primary: Box::new(primary),
                release,
                additional_release_failures,
                store,
                additional_store_failures,
            }
        }
    }
}

/// Withholds bytes whose physical release could not be confirmed.
///
/// Called on every cleanup path so that a failed explicit release can never be
/// converted back into admissible logical capacity.
fn quarantine_uncertain_bytes<A: DeviceAllocation>(
    device_store: &mut DeviceStore<A>,
    group: WeightGroupId,
    uncertain_bytes: u64,
) -> Option<DeviceStoreError> {
    if uncertain_bytes == 0 {
        return None;
    }
    match device_store.quarantine_bytes(uncertain_bytes) {
        Ok(()) => {
            // The release failure itself is returned to the caller and reported
            // once at the operational boundary. This records only the capacity
            // consequence, which the propagated error does not carry.
            atlas_utils::warn!(
                group_id = group.value(),
                quarantined_bytes = uncertain_bytes,
                total_quarantined_bytes = device_store.quarantined_bytes(),
                available_bytes = device_store.available_bytes(),
                "withheld device capacity whose physical release could not be confirmed"
            );
            None
        }
        Err(error) => Some(error),
    }
}

/// Collects the primary failure together with every cleanup failure.
///
/// A cleanup failure never replaces the primary failure, and cleanup never
/// stops early: all owned resources are released, accounting is restored, and
/// the failure transition is attempted regardless of earlier cleanup errors.
struct DeviceCleanup {
    primary: RuntimeError,
    release: Option<BackendError>,
    additional_release_failures: usize,
    store: Option<DeviceStoreError>,
    residency: Option<crate::ResidencyError>,
}

impl DeviceCleanup {
    const fn new(primary: RuntimeError) -> Self {
        Self {
            primary,
            release: None,
            additional_release_failures: 0,
            store: None,
            residency: None,
        }
    }

    fn absorb(&mut self, failures: ReleaseFailures) {
        if let Some((error, additional)) = failures.into_primary() {
            self.release = Some(error);
            self.additional_release_failures = additional;
        }
    }

    fn finish(self, group: WeightGroupId) -> RuntimeError {
        if self.release.is_none() && self.store.is_none() && self.residency.is_none() {
            return self.primary;
        }
        RuntimeError::DeviceCleanup {
            group,
            detail: Box::new(DeviceCleanupFailure::new(
                Box::new(self.primary),
                self.release,
                self.additional_release_failures,
                self.store,
                self.residency,
            )),
        }
    }
}

fn fail_device_staging<B: DeviceMemoryBackend>(
    device_store: &mut DeviceStore<B::Allocation>,
    device_memory: &mut B,
    residency: &mut ResidencyManager,
    group: WeightGroupId,
    staged: StagedDeviceWeightGroup<B::Allocation>,
    primary: RuntimeError,
) -> RuntimeError {
    let mut cleanup = DeviceCleanup::new(primary);
    let mut allocations = staged.into_allocations();
    let mut failures = ReleaseFailures::none();
    release_all(device_memory, &mut allocations, &mut failures);
    // Withhold uncertain bytes before the reservation is cancelled, so they are
    // never briefly admissible.
    let uncertain_bytes = failures.uncertain_bytes();
    cleanup.absorb(failures);
    // Allocations whose explicit release failed are still live and receive
    // exactly one Drop fallback here.
    drop(allocations);
    if let Some(error) = quarantine_uncertain_bytes(device_store, group, uncertain_bytes) {
        cleanup.store = Some(error);
    }
    match device_store.cancel_reservation(group) {
        Ok(()) => {}
        Err(error) => cleanup.store = Some(error),
    }
    match residency.apply(
        group,
        ResidencyTransition::FailDevice(FailureKind::Transfer),
    ) {
        Ok(()) => {}
        Err(error) => cleanup.residency = Some(error),
    }
    cleanup.finish(group)
}

fn fail_committed_device_group<B: DeviceMemoryBackend>(
    device_store: &mut DeviceStore<B::Allocation>,
    device_memory: &mut B,
    residency: &mut ResidencyManager,
    group: WeightGroupId,
    primary: RuntimeError,
) -> RuntimeError {
    let mut cleanup = DeviceCleanup::new(primary);
    match device_store.remove_group_unchecked(group) {
        Ok(stored) => {
            let mut allocations = stored.into_allocations();
            let mut failures = ReleaseFailures::none();
            release_all(device_memory, &mut allocations, &mut failures);
            let uncertain_bytes = failures.uncertain_bytes();
            cleanup.absorb(failures);
            drop(allocations);
            if let Some(error) = quarantine_uncertain_bytes(device_store, group, uncertain_bytes) {
                cleanup.store = Some(error);
            }
        }
        Err(error) => cleanup.store = Some(error),
    }
    match residency.apply(
        group,
        ResidencyTransition::FailDevice(FailureKind::Transfer),
    ) {
        Ok(()) => {}
        Err(error) => cleanup.residency = Some(error),
    }
    cleanup.finish(group)
}

fn cancel_device_reservation_after_begin_failure<A: DeviceAllocation>(
    device_store: &mut DeviceStore<A>,
    group: WeightGroupId,
    source: crate::ResidencyError,
) -> RuntimeError {
    let primary = RuntimeError::Residency(source);
    match device_store.cancel_reservation(group) {
        Ok(()) => primary,
        Err(cleanup) => RuntimeError::DeviceCleanup {
            group,
            detail: Box::new(DeviceCleanupFailure::new(
                Box::new(primary),
                None,
                0,
                Some(cleanup),
                None,
            )),
        },
    }
}

fn fail_device_eviction(
    residency: &mut ResidencyManager,
    group: WeightGroupId,
    primary: RuntimeError,
) -> RuntimeError {
    match residency.apply(
        group,
        ResidencyTransition::FailDevice(FailureKind::Eviction),
    ) {
        Ok(()) => primary,
        Err(cleanup) => RuntimeError::DeviceCleanup {
            group,
            detail: Box::new(DeviceCleanupFailure::new(
                Box::new(primary),
                None,
                0,
                None,
                Some(cleanup),
            )),
        },
    }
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

fn cancel_host_reservation_after_begin_failure(
    host_store: &mut HostStore,
    group: WeightGroupId,
    source: crate::ResidencyError,
) -> RuntimeError {
    let primary = RuntimeError::Residency(source);
    match host_store.cancel_reservation(group) {
        Ok(()) => primary,
        Err(cleanup) => RuntimeError::HostLoadStoreCleanup {
            group,
            primary: Box::new(primary),
            cleanup,
        },
    }
}

fn fail_host_load(
    host_store: &mut HostStore,
    residency: &mut ResidencyManager,
    group: WeightGroupId,
    reservation_active: bool,
    primary: RuntimeError,
) -> RuntimeError {
    if reservation_active {
        match host_store.cancel_reservation(group) {
            Ok(()) => {}
            Err(cleanup) => {
                return RuntimeError::HostLoadStoreCleanup {
                    group,
                    primary: Box::new(primary),
                    cleanup,
                };
            }
        }
    }
    match residency.apply(group, ResidencyTransition::FailHost(FailureKind::Load)) {
        Ok(()) => primary,
        Err(cleanup) => RuntimeError::HostLoadResidencyCleanup {
            group,
            primary: Box::new(primary),
            cleanup,
        },
    }
}

fn fail_committed_host_load(
    host_store: &mut HostStore,
    residency: &mut ResidencyManager,
    group: WeightGroupId,
    primary: RuntimeError,
) -> RuntimeError {
    match host_store.rollback_group(group) {
        Ok(()) => fail_host_load(host_store, residency, group, false, primary),
        Err(cleanup) => RuntimeError::HostLoadStoreCleanup {
            group,
            primary: Box::new(primary),
            cleanup,
        },
    }
}

fn fail_host_eviction(
    residency: &mut ResidencyManager,
    group: WeightGroupId,
    primary: RuntimeError,
) -> RuntimeError {
    match residency.apply(group, ResidencyTransition::FailHost(FailureKind::Eviction)) {
        Ok(()) => primary,
        Err(cleanup) => RuntimeError::HostEvictionResidencyCleanup {
            group,
            primary: Box::new(primary),
            cleanup,
        },
    }
}

fn stored_byte_len(
    tensor: TensorId,
    shape: &[u64],
    dtype: StoredDType,
) -> Result<u64, RuntimeError> {
    let mut elements = 1_u64;
    for dimension in shape {
        elements = match elements.checked_mul(*dimension) {
            Some(value) => value,
            None => return Err(RuntimeError::StoredByteLengthOverflow { tensor }),
        };
    }
    let bits = match elements.checked_mul(u64::from(dtype.bits_per_element())) {
        Some(value) => value,
        None => return Err(RuntimeError::StoredByteLengthOverflow { tensor }),
    };
    let whole_bytes = bits / 8;
    if bits % 8 == 0 {
        return Ok(whole_bytes);
    }
    match whole_bytes.checked_add(1) {
        Some(value) => Ok(value),
        None => Err(RuntimeError::StoredByteLengthOverflow { tensor }),
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use atlas_backends::{
        DeviceMemoryOperation, ReferenceDeviceMemory, ReferenceFaultPlan, ReferenceOperation,
        ReleaseKind,
    };
    use atlas_checkpoint::CheckpointSource;
    use atlas_core::{TensorSpec, WeightGroup, WeightGroupKind, WeightGroupMember};

    use super::*;
    use crate::{ResidencyTier, TierFailure};

    fn require_ok<T, E: std::fmt::Debug>(result: Result<T, E>) -> T {
        match result {
            Ok(value) => value,
            Err(error) => panic!("unexpected error: {error:?}"),
        }
    }

    fn runtime_device_capacity(weights: u64) -> RuntimeDeviceCapacity {
        require_ok(RuntimeDeviceCapacity::new(
            DeviceStoreCapacity::new(weights),
            ActivationStoreCapacity::new(0),
        ))
    }

    fn embedding_runtime_fixture(
        faults: ReferenceFaultPlan,
    ) -> (
        tempfile::TempDir,
        Runtime<ReferenceDeviceMemory>,
        WeightGroupId,
    ) {
        let directory = require_ok(tempfile::tempdir());
        let path = directory.path().join("embedding.safetensors");
        let header = br#"{"embedding.weight":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header);
        for value in [1.0_f32, 2.0, 3.0, 4.0] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        require_ok(fs::write(&path, bytes));
        let checkpoint = require_ok(CheckpointIndex::open(CheckpointSource::SingleFile(path)));
        let tensor = TensorId::from_name("embedding.weight");
        let group = WeightGroupId::new(80);
        let plan = require_ok(ModelPlan::new(
            "commit-failure",
            vec![TensorSpec::new(
                tensor,
                "embedding.weight",
                vec![2, 2],
                StoredDType::F32,
                None,
            )],
            vec![WeightGroup::new(
                group,
                WeightGroupKind::Embedding,
                vec![WeightGroupMember::new(tensor, TensorRole::Weight)],
            )],
            vec![atlas_core::Operation::new(
                OperationKind::Embedding,
                vec![group],
            )],
        ));
        let capacity = require_ok(RuntimeDeviceCapacity::new(
            DeviceStoreCapacity::new(16),
            ActivationStoreCapacity::new(8),
        ));
        let runtime = require_ok(Runtime::new(
            plan,
            checkpoint,
            HostStoreCapacity::new(16),
            capacity,
            ReferenceDeviceMemory::with_reported_capacity_and_fault_plan(24, faults),
        ));
        (directory, runtime, group)
    }

    fn stage_embedding_fixture(runtime: &mut Runtime<ReferenceDeviceMemory>, group: WeightGroupId) {
        require_ok(
            runtime.execute_scheduler_action(SchedulerAction::EnsureHost {
                group,
                operation_index: 0,
                execution: atlas_core::ExecutionContext::new(
                    atlas_core::ExecutionTraceId::new(1),
                    atlas_core::TokenId::new(0),
                    atlas_core::TokenPosition::new(0),
                ),
            }),
        );
        require_ok(
            runtime.execute_scheduler_action(SchedulerAction::EnsureDevice {
                group,
                operation_index: 0,
                execution: atlas_core::ExecutionContext::new(
                    atlas_core::ExecutionTraceId::new(1),
                    atlas_core::TokenId::new(0),
                    atlas_core::TokenPosition::new(0),
                ),
            }),
        );
    }

    #[test]
    fn embedding_cleanup_forced_commit_failure_recovers_and_releases_staged_output() {
        for (faults, quarantined) in [
            (ReferenceFaultPlan::new(), 0),
            (ReferenceFaultPlan::new().fail_release_on_call(1), 8),
        ] {
            let (_directory, mut runtime, group) = embedding_runtime_fixture(faults);
            stage_embedding_fixture(&mut runtime, group);
            runtime.activation_store.fail_next_commit_for_test();
            let probe = runtime.device_memory.probe();

            let result = runtime.execute_embedding_scheduler_action(SchedulerAction::Execute {
                operation_index: 0,
                input: OperationInput::Token {
                    execution: atlas_core::ExecutionContext::new(
                        atlas_core::ExecutionTraceId::new(1),
                        atlas_core::TokenId::new(1),
                        atlas_core::TokenPosition::new(0),
                    ),
                },
            });

            match result {
                Err(RuntimeError::ActivationStore {
                    source: ActivationStoreError::AccountingOverflow,
                    ..
                }) if quarantined == 0 => {}
                Err(RuntimeError::ActivationCleanup {
                    primary,
                    release: Some(_),
                    ..
                }) if quarantined != 0
                    && matches!(
                        *primary,
                        RuntimeError::ActivationStore {
                            source: ActivationStoreError::AccountingOverflow,
                            ..
                        }
                    ) => {}
                other => panic!("unexpected forced commit result: {other:?}"),
            }
            assert!(
                runtime
                    .activation_store
                    .activation(ActivationId::new(1))
                    .is_none()
            );
            assert_eq!(runtime.activation_store.resident_bytes(), 0);
            assert_eq!(runtime.activation_store.reserved_bytes(), 0);
            assert_eq!(runtime.activation_store.quarantined_bytes(), quarantined);
            assert_eq!(runtime.activation_store.available_bytes(), 8 - quarantined);
            assert!(runtime.host_store.group(group).is_some());
            assert!(runtime.device_store.group(group).is_some());
            let timeline = require_ok(probe.timeline());
            let operations: Vec<ReferenceOperation> = timeline
                .iter()
                .map(atlas_backends::ReferenceEvent::operation)
                .collect();
            assert!(operations.windows(3).any(|window| {
                window
                    == [
                        ReferenceOperation::ExecuteEmbedding,
                        ReferenceOperation::SynchronizeEmbedding,
                        ReferenceOperation::Memory(DeviceMemoryOperation::Release),
                    ]
            }));
            assert_eq!(
                timeline
                    .iter()
                    .filter(|event| event.release_kind() == Some(ReleaseKind::DropFallback))
                    .count(),
                usize::from(quarantined != 0)
            );
        }
    }

    #[test]
    fn activation_quarantine_eviction_composite_preserves_release_and_accounting_errors() {
        let faults = ReferenceFaultPlan::new().fail_release_on_call(1);
        let (_directory, mut runtime, group) = embedding_runtime_fixture(faults);
        stage_embedding_fixture(&mut runtime, group);
        let activation = match require_ok(runtime.execute_embedding_scheduler_action(
            SchedulerAction::Execute {
                operation_index: 0,
                input: OperationInput::Token {
                    execution: atlas_core::ExecutionContext::new(
                        atlas_core::ExecutionTraceId::new(1),
                        atlas_core::TokenId::new(0),
                        atlas_core::TokenPosition::new(0),
                    ),
                },
            },
        )) {
            SchedulerActionOutcome::Executed { activation, .. } => activation,
            other => panic!("unexpected outcome: {other:?}"),
        };
        runtime
            .activation_store
            .force_quarantined_bytes_for_test(u64::MAX);

        let result = runtime.evict_activation(activation);

        assert!(matches!(
            result,
            Err(RuntimeError::ActivationCleanup {
                primary,
                release: None,
                store: Some(store),
                additional_store_failures: 0,
                ..
            }) if matches!(*primary, RuntimeError::ActivationRelease { .. })
                && matches!(*store, ActivationStoreError::QuarantineOverflow)
        ));
        assert!(runtime.activation_store.activation(activation).is_none());
        assert!(runtime.device_store.group(group).is_some());
    }

    #[test]
    fn embedding_cleanup_multiple_allocations_continues_and_preserves_store_failures() {
        let device = atlas_backends::DeviceId::new(atlas_backends::BackendKind::Cpu, 0);
        let mut store = DeviceActivationStore::new(ActivationStoreCapacity::new(8), device);
        let activation = require_ok(store.reserve(8));
        let mut backend = ReferenceDeviceMemory::with_reported_capacity_and_fault_plan(
            8,
            ReferenceFaultPlan::new().fail_release_on_call(1),
        );
        let probe = backend.probe();
        let first = require_ok(backend.allocate_device_bytes(4));
        let second = require_ok(backend.allocate_device_bytes(4));
        let mut staged = StagedDeviceActivation::new(
            activation,
            StoredDType::F32,
            vec![1, 2],
            8,
            device,
            DeviceActivationSpan::new(0, 0, 4),
        );
        staged.push_allocation(first, 4);
        staged.push_allocation(second, 4);
        let primary = RuntimeError::ActivationStore {
            activation,
            source: ActivationStoreError::SpanLengthMismatch {
                expected: 8,
                actual: 4,
            },
        };

        let result = cleanup_staged_activation(
            &mut store,
            &mut backend,
            activation,
            staged,
            primary,
            atlas_core::ExecutionContext::new(
                atlas_core::ExecutionTraceId::new(1),
                atlas_core::TokenId::new(0),
                atlas_core::TokenPosition::new(0),
            ),
            0,
        );

        assert!(matches!(
            result,
            RuntimeError::ActivationCleanup {
                release: Some(_),
                additional_release_failures: 0,
                store: None,
                additional_store_failures: 0,
                ..
            }
        ));
        assert_eq!(store.reserved_bytes(), 0);
        assert_eq!(store.quarantined_bytes(), 4);
        assert_eq!(store.available_bytes(), 4);
        let timeline = require_ok(probe.timeline());
        let releases: Vec<(u64, ReleaseKind)> = timeline
            .iter()
            .filter_map(|event| {
                let kind = event.release_kind()?;
                let serial = event.allocation()?;
                Some((serial.value(), kind))
            })
            .collect();
        assert_eq!(
            releases,
            vec![(2, ReleaseKind::Explicit), (1, ReleaseKind::DropFallback)]
        );
        assert_eq!(
            timeline
                .iter()
                .filter(|event| {
                    event.operation() == ReferenceOperation::Memory(DeviceMemoryOperation::Release)
                        && event.allocation().map(|serial| serial.value()) == Some(1)
                })
                .count(),
            2
        );

        let activation = require_ok(store.reserve(4));
        let mut second_backend = ReferenceDeviceMemory::with_reported_capacity_and_fault_plan(
            4,
            ReferenceFaultPlan::new().fail_release_on_call(1),
        );
        let allocation = require_ok(second_backend.allocate_device_bytes(4));
        let mut staged = StagedDeviceActivation::new(
            activation,
            StoredDType::F32,
            vec![1, 1],
            4,
            device,
            DeviceActivationSpan::new(0, 0, 4),
        );
        staged.push_allocation(allocation, 4);
        store.force_quarantined_bytes_for_test(u64::MAX);
        store.force_reservation_id_for_test(ActivationId::new(999));
        let result = cleanup_staged_activation(
            &mut store,
            &mut second_backend,
            activation,
            staged,
            RuntimeError::ActivationByteOverflow {
                tensor: TensorId::new(999),
            },
            atlas_core::ExecutionContext::new(
                atlas_core::ExecutionTraceId::new(1),
                atlas_core::TokenId::new(0),
                atlas_core::TokenPosition::new(0),
            ),
            0,
        );
        assert!(matches!(
            result,
            RuntimeError::ActivationCleanup {
                store: Some(store),
                additional_store_failures: 1,
                ..
            } if matches!(*store, ActivationStoreError::QuarantineOverflow)
        ));
    }

    #[test]
    fn embedding_execution_detects_residency_store_disagreement_both_directions() {
        let (_directory, mut runtime, group) = embedding_runtime_fixture(ReferenceFaultPlan::new());
        stage_embedding_fixture(&mut runtime, group);
        require_ok(
            runtime
                .residency
                .apply(group, ResidencyTransition::BeginDeviceEviction),
        );
        require_ok(
            runtime
                .residency
                .apply(group, ResidencyTransition::CompleteDeviceEviction),
        );
        assert!(matches!(
            runtime.execute_embedding_scheduler_action(SchedulerAction::Execute {
                operation_index: 0,
                input: OperationInput::Token {
                    execution: atlas_core::ExecutionContext::new(
                        atlas_core::ExecutionTraceId::new(1),
                        atlas_core::TokenId::new(0),
                        atlas_core::TokenPosition::new(0)
                    )
                },
            }),
            Err(RuntimeError::DeviceStoreResidencyMismatch {
                device: TierState::Absent,
                store_present: true,
                ..
            })
        ));

        let (_directory, mut runtime, group) = embedding_runtime_fixture(ReferenceFaultPlan::new());
        stage_embedding_fixture(&mut runtime, group);
        let removed = require_ok(runtime.device_store.remove_group_unchecked(group));
        assert!(matches!(
            runtime.execute_embedding_scheduler_action(SchedulerAction::Execute {
                operation_index: 0,
                input: OperationInput::Token {
                    execution: atlas_core::ExecutionContext::new(
                        atlas_core::ExecutionTraceId::new(1),
                        atlas_core::TokenId::new(0),
                        atlas_core::TokenPosition::new(0)
                    )
                },
            }),
            Err(RuntimeError::DeviceStoreResidencyMismatch {
                device: TierState::Resident,
                store_present: false,
                ..
            })
        ));
        drop(removed);
    }

    #[test]
    fn embedding_execution_detects_complete_store_metadata_disagreement() {
        let (_directory, mut runtime, group) = embedding_runtime_fixture(ReferenceFaultPlan::new());
        stage_embedding_fixture(&mut runtime, group);
        let expected = match runtime.expected_groups.get_mut(&group) {
            Some(value) => value,
            None => panic!("embedding expected group is absent"),
        };
        expected.tensors[0].shape = vec![4, 1];
        expected.tensors[0].byte_len = 16;

        assert!(matches!(
            runtime.execute_embedding_scheduler_action(SchedulerAction::Execute {
                operation_index: 0,
                input: OperationInput::Token {
                    execution: atlas_core::ExecutionContext::new(
                        atlas_core::ExecutionTraceId::new(1),
                        atlas_core::TokenId::new(0),
                        atlas_core::TokenPosition::new(0)
                    )
                },
            }),
            Err(RuntimeError::DeviceStoreContentsMismatch { .. })
        ));
        assert!(runtime.host_store.group(group).is_some());
        assert!(runtime.device_store.group(group).is_some());
    }

    #[test]
    fn stored_byte_geometry_uses_ceil_for_sub_byte_dtypes_and_checks_overflow() {
        let tensor = TensorId::new(1);
        assert_eq!(
            require_ok(stored_byte_len(tensor, &[3], StoredDType::F4)),
            2
        );
        assert!(matches!(
            stored_byte_len(tensor, &[u64::MAX, 2], StoredDType::U8),
            Err(RuntimeError::StoredByteLengthOverflow { tensor: failed }) if failed == tensor
        ));
    }

    #[test]
    fn runtime_host_eviction_preserves_an_independent_resident_device_tier() {
        let directory = require_ok(tempfile::tempdir());
        let path = directory.path().join("one.safetensors");
        let header = br#"{"weight":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header);
        bytes.push(7);
        require_ok(fs::write(&path, bytes));
        let checkpoint = require_ok(CheckpointIndex::open(CheckpointSource::SingleFile(path)));
        let tensor = TensorId::from_name("weight");
        let group = WeightGroupId::new(9);
        let plan = require_ok(ModelPlan::new(
            "eviction-device-preservation",
            vec![TensorSpec::new(
                tensor,
                "weight",
                vec![1],
                StoredDType::U8,
                None,
            )],
            vec![WeightGroup::new(
                group,
                WeightGroupKind::Embedding,
                vec![WeightGroupMember::new(tensor, TensorRole::Weight)],
            )],
            Vec::new(),
        ));
        let mut runtime = require_ok(Runtime::new(
            plan,
            checkpoint,
            HostStoreCapacity::new(1),
            runtime_device_capacity(0),
            ReferenceDeviceMemory::new(),
        ));
        require_ok(
            runtime.execute_scheduler_action(SchedulerAction::EnsureHost {
                group,
                operation_index: 0,
                execution: atlas_core::ExecutionContext::new(
                    atlas_core::ExecutionTraceId::new(1),
                    atlas_core::TokenId::new(0),
                    atlas_core::TokenPosition::new(0),
                ),
            }),
        );
        require_ok(
            runtime
                .residency
                .apply(group, ResidencyTransition::BeginDeviceTransfer),
        );
        require_ok(
            runtime
                .residency
                .apply(group, ResidencyTransition::CompleteDeviceTransfer),
        );

        require_ok(runtime.evict_host_group(group));

        let state = match runtime.residency_state(group) {
            Some(value) => value,
            None => panic!("residency group missing"),
        };
        assert_eq!(state.host(), TierState::Absent);
        assert_eq!(state.device(), TierState::Resident);
        assert_ne!(
            state.device(),
            TierState::Failed(TierFailure::new(
                ResidencyTier::Device,
                FailureKind::Eviction,
            ))
        );
    }

    #[test]
    fn resident_state_without_complete_buffers_is_a_typed_invariant_failure() {
        let directory = require_ok(tempfile::tempdir());
        let path = directory.path().join("one.safetensors");
        let header = br#"{"weight":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header);
        bytes.push(7);
        require_ok(fs::write(&path, bytes));
        let checkpoint = require_ok(CheckpointIndex::open(CheckpointSource::SingleFile(path)));
        let tensor = TensorId::from_name("weight");
        let group = WeightGroupId::new(10);
        let plan = require_ok(ModelPlan::new(
            "resident-store-mismatch",
            vec![TensorSpec::new(
                tensor,
                "weight",
                vec![1],
                StoredDType::U8,
                None,
            )],
            vec![WeightGroup::new(
                group,
                WeightGroupKind::Embedding,
                vec![WeightGroupMember::new(tensor, TensorRole::Weight)],
            )],
            Vec::new(),
        ));
        let mut runtime = require_ok(Runtime::new(
            plan,
            checkpoint,
            HostStoreCapacity::new(1),
            runtime_device_capacity(0),
            ReferenceDeviceMemory::new(),
        ));
        require_ok(
            runtime
                .residency
                .apply(group, ResidencyTransition::BeginHostLoad),
        );
        require_ok(
            runtime
                .residency
                .apply(group, ResidencyTransition::CompleteHostLoad),
        );

        assert!(matches!(
            runtime.execute_scheduler_action(SchedulerAction::EnsureHost { group, operation_index: 0, execution: atlas_core::ExecutionContext::new(atlas_core::ExecutionTraceId::new(1), atlas_core::TokenId::new(0), atlas_core::TokenPosition::new(0)) }),
            Err(RuntimeError::HostStoreResidencyMismatch {
                group: failed_group,
                host: TierState::Resident,
                store_present: false,
            }) if failed_group == group
        ));
    }

    #[test]
    fn absent_state_with_owned_buffers_is_a_typed_invariant_failure() {
        let directory = require_ok(tempfile::tempdir());
        let path = directory.path().join("one.safetensors");
        let header = br#"{"weight":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header);
        bytes.push(7);
        require_ok(fs::write(&path, bytes));
        let checkpoint = require_ok(CheckpointIndex::open(CheckpointSource::SingleFile(path)));
        let tensor = TensorId::from_name("weight");
        let group = WeightGroupId::new(11);
        let plan = require_ok(ModelPlan::new(
            "absent-store-mismatch",
            vec![TensorSpec::new(
                tensor,
                "weight",
                vec![1],
                StoredDType::U8,
                None,
            )],
            vec![WeightGroup::new(
                group,
                WeightGroupKind::Embedding,
                vec![WeightGroupMember::new(tensor, TensorRole::Weight)],
            )],
            Vec::new(),
        ));
        let mut runtime = require_ok(Runtime::new(
            plan,
            checkpoint,
            HostStoreCapacity::new(1),
            runtime_device_capacity(0),
            ReferenceDeviceMemory::new(),
        ));
        require_ok(
            runtime.execute_scheduler_action(SchedulerAction::EnsureHost {
                group,
                operation_index: 0,
                execution: atlas_core::ExecutionContext::new(
                    atlas_core::ExecutionTraceId::new(1),
                    atlas_core::TokenId::new(0),
                    atlas_core::TokenPosition::new(0),
                ),
            }),
        );
        require_ok(
            runtime
                .residency
                .apply(group, ResidencyTransition::BeginHostEviction),
        );
        require_ok(
            runtime
                .residency
                .apply(group, ResidencyTransition::CompleteHostEviction),
        );

        assert!(matches!(
            runtime.execute_scheduler_action(SchedulerAction::EnsureHost { group, operation_index: 0, execution: atlas_core::ExecutionContext::new(atlas_core::ExecutionTraceId::new(1), atlas_core::TokenId::new(0), atlas_core::TokenPosition::new(0)) }),
            Err(RuntimeError::HostStoreResidencyMismatch {
                group: failed_group,
                host: TierState::Absent,
                store_present: true,
            }) if failed_group == group
        ));
    }

    #[test]
    fn eviction_with_missing_buffers_fails_the_active_eviction() {
        let directory = require_ok(tempfile::tempdir());
        let path = directory.path().join("one.safetensors");
        let header = br#"{"weight":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header);
        bytes.push(7);
        require_ok(fs::write(&path, bytes));
        let checkpoint = require_ok(CheckpointIndex::open(CheckpointSource::SingleFile(path)));
        let tensor = TensorId::from_name("weight");
        let group = WeightGroupId::new(12);
        let plan = require_ok(ModelPlan::new(
            "eviction-missing-buffer",
            vec![TensorSpec::new(
                tensor,
                "weight",
                vec![1],
                StoredDType::U8,
                None,
            )],
            vec![WeightGroup::new(
                group,
                WeightGroupKind::Embedding,
                vec![WeightGroupMember::new(tensor, TensorRole::Weight)],
            )],
            Vec::new(),
        ));
        let mut runtime = require_ok(Runtime::new(
            plan,
            checkpoint,
            HostStoreCapacity::new(1),
            runtime_device_capacity(0),
            ReferenceDeviceMemory::new(),
        ));
        require_ok(
            runtime
                .residency
                .apply(group, ResidencyTransition::BeginHostLoad),
        );
        require_ok(
            runtime
                .residency
                .apply(group, ResidencyTransition::CompleteHostLoad),
        );

        assert!(matches!(
            runtime.evict_host_group(group),
            Err(RuntimeError::HostStore {
                source: crate::HostStoreError::MissingGroup { group: failed_group },
                ..
            }) if failed_group == group
        ));
        assert!(matches!(
            runtime.residency_state(group).map(ResidencyState::host),
            Some(TierState::Failed(failure))
                if failure == TierFailure::new(ResidencyTier::Host, FailureKind::Eviction)
        ));
    }
}

#[cfg(test)]
mod device_invariant_tests {
    use std::fs;

    use atlas_backends::{
        DeviceMemoryOperation, DeviceMemoryOutcome, ReferenceDeviceMemory, ReferenceFaultPlan,
        ReferenceMemoryProbe, ReleaseKind,
    };
    use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
    use atlas_core::{
        ModelPlan, StoredDType, TensorId, TensorRole, TensorSpec, WeightGroup, WeightGroupId,
        WeightGroupKind, WeightGroupMember,
    };

    use super::*;
    use crate::{DeviceStoreCapacity, HostStoreCapacity, SchedulerAction};

    fn require_ok<T, E: std::fmt::Debug>(result: Result<T, E>) -> T {
        match result {
            Ok(value) => value,
            Err(error) => panic!("unexpected error: {error:?}"),
        }
    }

    fn runtime_device_capacity(weights: u64) -> RuntimeDeviceCapacity {
        require_ok(RuntimeDeviceCapacity::new(
            DeviceStoreCapacity::new(weights),
            ActivationStoreCapacity::new(0),
        ))
    }

    /// Every completed release, in order, with how it was performed.
    ///
    /// Counting the kind matters: a `Drop` fallback also completes a release,
    /// so a test that only counted releases would not notice the disappearance
    /// of explicit cleanup.
    fn explicit_release_kinds(probe: &ReferenceMemoryProbe) -> Vec<ReleaseKind> {
        let events = require_ok(probe.events());
        events
            .iter()
            .filter(|event| {
                event.operation() == DeviceMemoryOperation::Release
                    && event.outcome() == DeviceMemoryOutcome::Completed
            })
            .filter_map(atlas_backends::DeviceMemoryEvent::release_kind)
            .collect()
    }

    fn runtime_fixture(
        group: WeightGroupId,
    ) -> (tempfile::TempDir, Runtime<ReferenceDeviceMemory>) {
        faulted_runtime_fixture(group, ReferenceFaultPlan::new())
    }

    fn faulted_runtime_fixture(
        group: WeightGroupId,
        faults: ReferenceFaultPlan,
    ) -> (tempfile::TempDir, Runtime<ReferenceDeviceMemory>) {
        let directory = require_ok(tempfile::tempdir());
        let path = directory.path().join("one.safetensors");
        let header = br#"{"weight":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header);
        bytes.push(7);
        require_ok(fs::write(&path, bytes));
        let checkpoint = require_ok(CheckpointIndex::open(CheckpointSource::SingleFile(path)));
        let tensor = TensorId::from_name("weight");
        let plan = require_ok(ModelPlan::new(
            "device-invariants",
            vec![TensorSpec::new(
                tensor,
                "weight",
                vec![1],
                StoredDType::U8,
                None,
            )],
            vec![WeightGroup::new(
                group,
                WeightGroupKind::Embedding,
                vec![WeightGroupMember::new(tensor, TensorRole::Weight)],
            )],
            Vec::new(),
        ));
        let runtime = require_ok(Runtime::new(
            plan,
            checkpoint,
            HostStoreCapacity::new(1),
            runtime_device_capacity(1),
            ReferenceDeviceMemory::with_reported_capacity_and_fault_plan(1, faults),
        ));
        (directory, runtime)
    }

    #[test]
    fn ensure_device_detects_device_store_residency_disagreement_both_directions() {
        let group = WeightGroupId::new(70);
        let (_directory, mut runtime) = runtime_fixture(group);
        require_ok(
            runtime.execute_scheduler_action(SchedulerAction::EnsureHost {
                group,
                operation_index: 0,
                execution: atlas_core::ExecutionContext::new(
                    atlas_core::ExecutionTraceId::new(1),
                    atlas_core::TokenId::new(0),
                    atlas_core::TokenPosition::new(0),
                ),
            }),
        );

        require_ok(
            runtime
                .residency
                .apply(group, ResidencyTransition::BeginDeviceTransfer),
        );
        require_ok(
            runtime
                .residency
                .apply(group, ResidencyTransition::CompleteDeviceTransfer),
        );
        assert!(matches!(
            runtime.execute_scheduler_action(SchedulerAction::EnsureDevice { group, operation_index: 0, execution: atlas_core::ExecutionContext::new(atlas_core::ExecutionTraceId::new(1), atlas_core::TokenId::new(0), atlas_core::TokenPosition::new(0)) }),
            Err(RuntimeError::DeviceStoreResidencyMismatch {
                group: failed,
                device: TierState::Resident,
                store_present: false,
            }) if failed == group
        ));

        let group = WeightGroupId::new(71);
        let (_directory, mut runtime) = runtime_fixture(group);
        require_ok(
            runtime.execute_scheduler_action(SchedulerAction::EnsureHost {
                group,
                operation_index: 0,
                execution: atlas_core::ExecutionContext::new(
                    atlas_core::ExecutionTraceId::new(1),
                    atlas_core::TokenId::new(0),
                    atlas_core::TokenPosition::new(0),
                ),
            }),
        );
        require_ok(
            runtime.execute_scheduler_action(SchedulerAction::EnsureDevice {
                group,
                operation_index: 0,
                execution: atlas_core::ExecutionContext::new(
                    atlas_core::ExecutionTraceId::new(1),
                    atlas_core::TokenId::new(0),
                    atlas_core::TokenPosition::new(0),
                ),
            }),
        );
        require_ok(
            runtime
                .residency
                .apply(group, ResidencyTransition::BeginDeviceEviction),
        );
        require_ok(
            runtime
                .residency
                .apply(group, ResidencyTransition::CompleteDeviceEviction),
        );
        assert!(matches!(
            runtime.execute_scheduler_action(SchedulerAction::EnsureDevice { group, operation_index: 0, execution: atlas_core::ExecutionContext::new(atlas_core::ExecutionTraceId::new(1), atlas_core::TokenId::new(0), atlas_core::TokenPosition::new(0)) }),
            Err(RuntimeError::DeviceStoreResidencyMismatch {
                group: failed,
                device: TierState::Absent,
                store_present: true,
            }) if failed == group
        ));
    }

    #[test]
    fn ensure_device_detects_host_store_residency_disagreement_both_directions() {
        let group = WeightGroupId::new(72);
        let (_directory, mut runtime) = runtime_fixture(group);
        require_ok(
            runtime
                .residency
                .apply(group, ResidencyTransition::BeginHostLoad),
        );
        require_ok(
            runtime
                .residency
                .apply(group, ResidencyTransition::CompleteHostLoad),
        );
        assert!(matches!(
            runtime.execute_scheduler_action(SchedulerAction::EnsureDevice { group, operation_index: 0, execution: atlas_core::ExecutionContext::new(atlas_core::ExecutionTraceId::new(1), atlas_core::TokenId::new(0), atlas_core::TokenPosition::new(0)) }),
            Err(RuntimeError::HostStoreResidencyMismatch {
                group: failed,
                host: TierState::Resident,
                store_present: false,
            }) if failed == group
        ));

        let group = WeightGroupId::new(73);
        let (_directory, mut runtime) = runtime_fixture(group);
        require_ok(
            runtime.execute_scheduler_action(SchedulerAction::EnsureHost {
                group,
                operation_index: 0,
                execution: atlas_core::ExecutionContext::new(
                    atlas_core::ExecutionTraceId::new(1),
                    atlas_core::TokenId::new(0),
                    atlas_core::TokenPosition::new(0),
                ),
            }),
        );
        require_ok(
            runtime
                .residency
                .apply(group, ResidencyTransition::BeginHostEviction),
        );
        require_ok(
            runtime
                .residency
                .apply(group, ResidencyTransition::CompleteHostEviction),
        );
        assert!(matches!(
            runtime.execute_scheduler_action(SchedulerAction::EnsureDevice { group, operation_index: 0, execution: atlas_core::ExecutionContext::new(atlas_core::ExecutionTraceId::new(1), atlas_core::TokenId::new(0), atlas_core::TokenPosition::new(0)) }),
            Err(RuntimeError::HostStoreResidencyMismatch {
                group: failed,
                host: TierState::Absent,
                store_present: true,
            }) if failed == group
        ));
    }

    #[test]
    fn commit_failure_returns_staged_ownership_for_cleanup() {
        let group = WeightGroupId::new(75);
        let (_directory, mut runtime) = runtime_fixture(group);
        require_ok(
            runtime.execute_scheduler_action(SchedulerAction::EnsureHost {
                group,
                operation_index: 0,
                execution: atlas_core::ExecutionContext::new(
                    atlas_core::ExecutionTraceId::new(1),
                    atlas_core::TokenId::new(0),
                    atlas_core::TokenPosition::new(0),
                ),
            }),
        );
        let probe = runtime.device_memory.probe();
        require_ok(runtime.device_store.reserve_group(group, 1));
        require_ok(
            runtime
                .residency
                .apply(group, ResidencyTransition::BeginDeviceTransfer),
        );
        let mut staged = StagedDeviceWeightGroup::new(group);
        let allocation = require_ok(runtime.device_memory.allocate_device_bytes(1));
        staged.push_allocation(allocation, 1);
        let primary = RuntimeError::DeviceStore {
            group,
            source: DeviceStoreError::GroupHasNoAllocations { group },
        };

        let error = fail_device_staging(
            &mut runtime.device_store,
            &mut runtime.device_memory,
            &mut runtime.residency,
            group,
            staged,
            primary,
        );

        assert!(matches!(
            error,
            RuntimeError::DeviceStore {
                source: DeviceStoreError::GroupHasNoAllocations { .. },
                ..
            }
        ));
        assert!(runtime.device_store.group(group).is_none());
        assert_eq!(runtime.device_store.reserved_bytes(), 0);
        assert_eq!(runtime.device_store.reservation_group(), None);
        assert!(matches!(
            runtime.residency_state(group).map(ResidencyState::device),
            Some(TierState::Failed(_))
        ));
        assert_eq!(explicit_release_kinds(&probe), vec![ReleaseKind::Explicit]);
        assert!(runtime.host_store().group(group).is_some());
    }

    #[test]
    fn completion_transition_failure_removes_committed_group_and_releases_allocations() {
        let group = WeightGroupId::new(76);
        let (_directory, mut runtime) = runtime_fixture(group);
        require_ok(
            runtime.execute_scheduler_action(SchedulerAction::EnsureHost {
                group,
                operation_index: 0,
                execution: atlas_core::ExecutionContext::new(
                    atlas_core::ExecutionTraceId::new(1),
                    atlas_core::TokenId::new(0),
                    atlas_core::TokenPosition::new(0),
                ),
            }),
        );
        require_ok(
            runtime.execute_scheduler_action(SchedulerAction::EnsureDevice {
                group,
                operation_index: 0,
                execution: atlas_core::ExecutionContext::new(
                    atlas_core::ExecutionTraceId::new(1),
                    atlas_core::TokenId::new(0),
                    atlas_core::TokenPosition::new(0),
                ),
            }),
        );
        let probe = runtime.device_memory.probe();
        assert_eq!(runtime.device_store.resident_bytes(), 1);
        let primary = RuntimeError::Residency(crate::ResidencyError::UnknownGroup { group });

        let error = fail_committed_device_group(
            &mut runtime.device_store,
            &mut runtime.device_memory,
            &mut runtime.residency,
            group,
            primary,
        );

        match error {
            RuntimeError::DeviceCleanup {
                group: failed,
                detail,
            } => {
                assert_eq!(failed, group);
                assert!(matches!(detail.primary(), RuntimeError::Residency(_)));
                assert!(detail.residency().is_some());
                assert!(detail.release().is_none());
                assert!(detail.store().is_none());
                assert_eq!(detail.additional_release_failures(), 0);
            }
            other => panic!("expected a composite cleanup failure, got {other:?}"),
        }
        assert!(runtime.device_store.group(group).is_none());
        assert_eq!(runtime.device_store.resident_bytes(), 0);
        assert_eq!(explicit_release_kinds(&probe), vec![ReleaseKind::Explicit]);
    }

    #[test]
    fn completion_transition_release_failure_quarantines_committed_capacity() {
        let group = WeightGroupId::new(79);
        let (_directory, mut runtime) =
            faulted_runtime_fixture(group, ReferenceFaultPlan::new().fail_release_on_call(1));
        require_ok(
            runtime.execute_scheduler_action(SchedulerAction::EnsureHost {
                group,
                operation_index: 0,
                execution: atlas_core::ExecutionContext::new(
                    atlas_core::ExecutionTraceId::new(1),
                    atlas_core::TokenId::new(0),
                    atlas_core::TokenPosition::new(0),
                ),
            }),
        );
        require_ok(
            runtime.execute_scheduler_action(SchedulerAction::EnsureDevice {
                group,
                operation_index: 0,
                execution: atlas_core::ExecutionContext::new(
                    atlas_core::ExecutionTraceId::new(1),
                    atlas_core::TokenId::new(0),
                    atlas_core::TokenPosition::new(0),
                ),
            }),
        );
        let probe = runtime.device_memory.probe();
        assert_eq!(runtime.device_store.resident_bytes(), 1);
        assert_eq!(runtime.device_store.quarantined_bytes(), 0);
        let primary = RuntimeError::Residency(crate::ResidencyError::UnknownGroup { group });

        let error = fail_committed_device_group(
            &mut runtime.device_store,
            &mut runtime.device_memory,
            &mut runtime.residency,
            group,
            primary,
        );

        match error {
            RuntimeError::DeviceCleanup { detail, .. } => {
                assert!(matches!(detail.primary(), RuntimeError::Residency(_)));
                assert!(matches!(
                    detail.release(),
                    Some(atlas_backends::BackendError::ReferenceMemoryFault {
                        operation: DeviceMemoryOperation::Release,
                        call: 1,
                    })
                ));
            }
            other => panic!("expected a composite cleanup failure, got {other:?}"),
        }
        assert!(runtime.device_store.group(group).is_none());
        assert_eq!(runtime.device_store.resident_bytes(), 0);
        assert_eq!(runtime.device_store.quarantined_bytes(), 1);
        assert_eq!(runtime.device_store.available_bytes(), 0);
        assert_eq!(
            explicit_release_kinds(&probe),
            vec![ReleaseKind::DropFallback]
        );
        assert!(runtime.host_store().group(group).is_some());
    }

    #[test]
    fn device_recovery_rejects_active_reservation() {
        let group = WeightGroupId::new(77);
        let (_directory, mut runtime) = runtime_fixture(group);
        require_ok(
            runtime.execute_scheduler_action(SchedulerAction::EnsureHost {
                group,
                operation_index: 0,
                execution: atlas_core::ExecutionContext::new(
                    atlas_core::ExecutionTraceId::new(1),
                    atlas_core::TokenId::new(0),
                    atlas_core::TokenPosition::new(0),
                ),
            }),
        );
        require_ok(
            runtime
                .residency
                .apply(group, ResidencyTransition::BeginDeviceTransfer),
        );
        require_ok(runtime.residency.apply(
            group,
            ResidencyTransition::FailDevice(FailureKind::Transfer),
        ));
        require_ok(runtime.device_store.reserve_group(group, 1));

        assert!(matches!(
            runtime.recover_device_group(group),
            Err(RuntimeError::DeviceRecoveryStoreMismatch {
                group: failed,
                store_present: false,
                reservation_group: Some(reserved),
            }) if failed == group && reserved == group
        ));
    }

    #[test]
    fn device_recovery_rejects_committed_buffers() {
        let group = WeightGroupId::new(78);
        let (_directory, mut runtime) = runtime_fixture(group);
        require_ok(
            runtime.execute_scheduler_action(SchedulerAction::EnsureHost {
                group,
                operation_index: 0,
                execution: atlas_core::ExecutionContext::new(
                    atlas_core::ExecutionTraceId::new(1),
                    atlas_core::TokenId::new(0),
                    atlas_core::TokenPosition::new(0),
                ),
            }),
        );
        require_ok(
            runtime.execute_scheduler_action(SchedulerAction::EnsureDevice {
                group,
                operation_index: 0,
                execution: atlas_core::ExecutionContext::new(
                    atlas_core::ExecutionTraceId::new(1),
                    atlas_core::TokenId::new(0),
                    atlas_core::TokenPosition::new(0),
                ),
            }),
        );
        require_ok(
            runtime
                .residency
                .apply(group, ResidencyTransition::BeginDeviceEviction),
        );
        require_ok(runtime.residency.apply(
            group,
            ResidencyTransition::FailDevice(FailureKind::Eviction),
        ));

        assert!(matches!(
            runtime.recover_device_group(group),
            Err(RuntimeError::DeviceRecoveryStoreMismatch {
                group: failed,
                store_present: true,
                reservation_group: None,
            }) if failed == group
        ));
    }

    #[test]
    fn host_eviction_is_rejected_during_device_loading() {
        let group = WeightGroupId::new(74);
        let (_directory, mut runtime) = runtime_fixture(group);
        require_ok(
            runtime.execute_scheduler_action(SchedulerAction::EnsureHost {
                group,
                operation_index: 0,
                execution: atlas_core::ExecutionContext::new(
                    atlas_core::ExecutionTraceId::new(1),
                    atlas_core::TokenId::new(0),
                    atlas_core::TokenPosition::new(0),
                ),
            }),
        );
        require_ok(
            runtime
                .residency
                .apply(group, ResidencyTransition::BeginDeviceTransfer),
        );

        assert!(matches!(
            runtime.evict_host_group(group),
            Err(RuntimeError::Residency(
                crate::ResidencyError::IllegalTransition { .. }
            ))
        ));
        assert!(runtime.host_store().group(group).is_some());
        assert_eq!(
            runtime.residency_state(group).map(ResidencyState::host),
            Some(TierState::Resident)
        );
    }
}

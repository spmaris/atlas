#[cfg(test)]
#[path = "forward_corrections_tests.rs"]
mod corrections_tests;

#[cfg(test)]
#[path = "forward_hyper_connection_tests.rs"]
mod hyper_connection_tests;

#[cfg(test)]
#[path = "forward_latent_attention_tests.rs"]
mod latent_attention_tests;

#[cfg(test)]
#[path = "forward_qat_tests.rs"]
mod qat_tests;

#[cfg(test)]
#[allow(
    dead_code,
    reason = "the shared forward oracle is included whole; this module uses a subset"
)]
#[path = "forward_shared_expert_tests.rs"]
mod shared_expert_tests;

use std::time::Instant;

use atlas_backends::{
    ActivationQuantizationExecutionBackend, BackendError, Bf16RoundingExecutionBackend,
    BlockScaledFp8LinearBackend, BoundedF32ReadbackBackend, DeviceAllocation, DeviceAllocationView,
    DeviceAllocationViewMut, DeviceId, DeviceMemoryBackend, EmbeddingExecutionBackend,
    HyperConnectionExecutionBackend, KvFakeQuantizationExecutionBackend, LinearExecutionBackend,
    MultiplyExecutionBackend, NumericalExecutionOperation, PackedF4ExecutionBackend,
    ResidualExecutionBackend, RmsNormalizationExecutionBackend, RotaryExecutionBackend,
    RouterScoreReadbackBackend, ScaleExecutionBackend, SiluExecutionBackend,
    SingleTokenAttentionExecutionBackend, SinkAttentionExecutionBackend,
    TailRotaryExecutionBackend, UnweightedRmsNormalizationExecutionBackend,
};
use atlas_core::{
    ActivationId, AttentionPlan, ExecutionContext, NormalizationPlan, OperationKind,
    RmsNormalizationPlan, StoredDType, TensorId, TensorRole, TokenId, WeightGroupId,
    WeightGroupKind,
};

use super::quantization_execution::{Timing, round_bf16_in_place};
use crate::{
    ActivationStoreError, CleanupStatus, DeviceActivationSpan, DeviceActivationStore, DeviceStore,
    OperationInput, PreparationMeasurements, Runtime, RuntimeError, SchedulerAction,
    SchedulerActionOutcome, StagedDeviceActivation, TierState, TokenExecution, TokenSummary,
    runtime::{cancel_activation_reservation, cleanup_staged_activation},
};

#[derive(Clone, Debug, PartialEq)]
pub struct ForwardOutcome {
    logits: ActivationId,
    selected_token: TokenId,
    summary: TokenSummary,
}

impl ForwardOutcome {
    #[must_use]
    pub const fn logits(&self) -> ActivationId {
        self.logits
    }

    #[must_use]
    pub const fn selected_token(&self) -> TokenId {
        self.selected_token
    }

    #[must_use]
    pub const fn summary(&self) -> &TokenSummary {
        &self.summary
    }

    #[must_use]
    pub fn into_summary(self) -> TokenSummary {
        self.summary
    }
}

/// Selects the next token deterministically from host `F32` logits.
///
/// Every element is checked for finiteness before a selection is published so
/// a trailing `NaN` or infinity is never silently ignored. Ties are broken in
/// favor of the lower vocabulary index (`TokenId`).
pub fn select_next_token(logits: &[f32]) -> Result<TokenId, RuntimeError> {
    if logits.is_empty() {
        return Err(RuntimeError::EmptyLogitsSelection);
    }
    let mut best_index = 0_usize;
    let mut best_value = f32::NEG_INFINITY;
    for (index, &value) in logits.iter().enumerate() {
        if !value.is_finite() {
            return Err(RuntimeError::NonFiniteLogit {
                vocabulary_index: index,
                bits: value.to_bits(),
            });
        }
        if index == 0 || value > best_value {
            best_index = index;
            best_value = value;
        }
    }
    let token = match u64::try_from(best_index) {
        Ok(value) => value,
        Err(_) => return Err(RuntimeError::ForwardContract),
    };
    Ok(TokenId::new(token))
}

struct CheckedResidual {
    left: ActivationId,
    right: ActivationId,
    hidden_size: u64,
    output_bytes: u64,
}

struct CheckedFinalNormalization {
    input: ActivationId,
    group: WeightGroupId,
    tensor: TensorId,
    dtype: StoredDType,
    plan: RmsNormalizationPlan,
    output_bytes: u64,
}

/// Strict single-row view: only a committed F32 `[1, width]` activation is
/// accepted. Any other row count is refused through the caller's own typed
/// contract error, so every single-row consumer rejects multi-row (residual
/// stream) activations explicitly. Multi-row consumers use
/// `DeviceActivationStore::rows_view`.
pub(crate) fn activation_view_1d<A: DeviceAllocation>(
    store: &DeviceActivationStore<A>,
    id: ActivationId,
    expected_width: Option<u64>,
    device: DeviceId,
    contract_error: impl Fn() -> RuntimeError,
    backend_error: impl FnOnce(BackendError) -> RuntimeError,
) -> Result<(DeviceAllocationView<'_, A>, u64, u64), RuntimeError> {
    let activation = match store.activation(id) {
        Some(value) => value,
        None => return Err(contract_error()),
    };
    if activation.logical_dtype() != StoredDType::F32
        || activation.device_id() != device
        || activation.shape().len() != 2
        || activation.shape()[0] != 1
    {
        return Err(contract_error());
    }
    let width = activation.shape()[1];
    if width == 0 {
        return Err(contract_error());
    }
    if let Some(expected) = expected_width
        && width != expected
    {
        return Err(contract_error());
    }
    let bytes = match width.checked_mul(4) {
        Some(value) => value,
        None => return Err(contract_error()),
    };
    if activation.byte_len() != bytes || activation.span().length() != bytes {
        return Err(contract_error());
    }
    let span = activation.span();
    let owned = match activation.allocations().get(span.allocation_index()) {
        Some(value) => value,
        None => return Err(contract_error()),
    };
    if owned.byte_len() != owned.allocation().byte_len() {
        return Err(contract_error());
    }
    let view = match DeviceAllocationView::new(owned.allocation(), span.offset(), span.length()) {
        Ok(value) => value,
        Err(source) => return Err(backend_error(source)),
    };
    if view.device_id() != device || !view.offset().is_multiple_of(4) {
        return Err(contract_error());
    }
    Ok((view, width, bytes))
}

fn weight_view_1d<A: DeviceAllocation>(
    store: &DeviceStore<A>,
    group: WeightGroupId,
    tensor: TensorId,
    operation: usize,
) -> Result<DeviceAllocationView<'_, A>, RuntimeError> {
    let stored_group = match store.group(group) {
        Some(value) => value,
        None => return Err(RuntimeError::NormalizationContract { operation }),
    };
    let stored_tensor = match stored_group.tensor(tensor) {
        Some(value) => value,
        None => return Err(RuntimeError::NormalizationContract { operation }),
    };
    let span = stored_tensor.span();
    let allocation = match stored_group.allocations().get(span.allocation_index()) {
        Some(value) => value,
        None => return Err(RuntimeError::NormalizationContract { operation }),
    };
    if allocation.byte_len() != allocation.allocation().byte_len() {
        return Err(RuntimeError::NormalizationContract { operation });
    }
    match DeviceAllocationView::new(allocation.allocation(), span.offset(), span.length()) {
        Ok(value) => Ok(value),
        Err(source) => Err(RuntimeError::NormalizationBackend {
            operation,
            phase: NumericalExecutionOperation::Execute,
            source,
        }),
    }
}

impl<B: DeviceMemoryBackend> Runtime<B> {
    fn validate_residual(
        &self,
        operation: usize,
        input: OperationInput,
    ) -> Result<CheckedResidual, RuntimeError> {
        let op = match self.plan.operations().get(operation) {
            Some(value) => value,
            None => {
                return Err(RuntimeError::Scheduler(
                    crate::SchedulerError::UnknownOperation {
                        operation_index: operation,
                    },
                ));
            }
        };
        if !matches!(op.kind(), OperationKind::Residual { .. })
            || op.required_weight_groups().len() != 0
            || op.routed_weight_groups().is_some()
        {
            return Err(RuntimeError::ResidualContract { operation });
        }
        let (left, right) = match input {
            OperationInput::Residual { left, right, .. } => (left, right),
            _ => return Err(RuntimeError::ResidualContract { operation }),
        };
        let device = self.device_memory.device().id();
        let (_, hidden_size, output_bytes) = match activation_view_1d(
            &self.activation_store,
            left,
            None,
            device,
            || RuntimeError::ResidualContract { operation },
            |source| RuntimeError::ResidualBackend {
                operation,
                phase: NumericalExecutionOperation::Execute,
                source,
            },
        ) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        match activation_view_1d(
            &self.activation_store,
            right,
            Some(hidden_size),
            device,
            || RuntimeError::ResidualContract { operation },
            |source| RuntimeError::ResidualBackend {
                operation,
                phase: NumericalExecutionOperation::Execute,
                source,
            },
        ) {
            Ok(_) => {}
            Err(error) => return Err(error),
        }
        Ok(CheckedResidual {
            left,
            right,
            hidden_size,
            output_bytes,
        })
    }

    fn validate_final_normalization(
        &self,
        operation: usize,
        input: OperationInput,
    ) -> Result<CheckedFinalNormalization, RuntimeError> {
        let op = match self.plan.operations().get(operation) {
            Some(value) => value,
            None => {
                return Err(RuntimeError::Scheduler(
                    crate::SchedulerError::UnknownOperation {
                        operation_index: operation,
                    },
                ));
            }
        };
        let plan = match (op.kind(), op.normalization()) {
            (OperationKind::FinalNormalization, Some(NormalizationPlan::Rms(plan))) => plan,
            _ => return Err(RuntimeError::NormalizationContract { operation }),
        };
        let activation = match input {
            OperationInput::Activation { activation, .. } => activation,
            _ => return Err(RuntimeError::NormalizationContract { operation }),
        };
        if op.routed_weight_groups().is_some() {
            return Err(RuntimeError::NormalizationContract { operation });
        }
        let mut required = op.required_weight_groups();
        let group = match required.next() {
            Some(value) if required.next().is_none() => value,
            _ => return Err(RuntimeError::NormalizationContract { operation }),
        };
        let expected = match self.expected_groups.get(&group) {
            Some(value) => value,
            None => return Err(RuntimeError::UnknownWeightGroup { group }),
        };
        if expected.kind != WeightGroupKind::Normalization || expected.tensors.len() != 1 {
            return Err(RuntimeError::NormalizationContract { operation });
        }
        let tensor = &expected.tensors[0];
        if tensor.role != TensorRole::Normalization
            || tensor.shape != [plan.hidden_size()]
            || !matches!(tensor.stored_dtype, StoredDType::F32 | StoredDType::Bf16)
        {
            return Err(RuntimeError::NormalizationContract { operation });
        }
        let state = match self.residency.state(group) {
            Some(value) => value,
            None => return Err(RuntimeError::UnknownWeightGroup { group }),
        };
        if state.device() != TierState::Resident {
            return Err(RuntimeError::DeviceStateNotReady {
                group,
                device: state.device(),
            });
        }
        match self.device_store.validate_complete_group(
            group,
            &expected.tensor_ids,
            expected.byte_len,
        ) {
            Ok(()) => {}
            Err(source) => {
                return Err(RuntimeError::DeviceStoreContentsMismatch {
                    group,
                    device: state.device(),
                    source,
                });
            }
        }
        let stored_group = match self.device_store.group(group) {
            Some(value) => value,
            None => {
                return Err(RuntimeError::DeviceStoreResidencyMismatch {
                    group,
                    device: state.device(),
                    store_present: false,
                });
            }
        };
        let stored_tensor = match stored_group.tensor(tensor.id) {
            Some(value) => value,
            None => return Err(RuntimeError::NormalizationContract { operation }),
        };
        let device = self.device_memory.device().id();
        if stored_tensor.role() != TensorRole::Normalization
            || stored_tensor.shape() != tensor.shape
            || stored_tensor.stored_dtype() != tensor.stored_dtype
            || stored_tensor.byte_len() != tensor.byte_len
            || stored_tensor.device_id() != device
        {
            return Err(RuntimeError::NormalizationContract { operation });
        }
        let weight_view = match weight_view_1d(&self.device_store, group, tensor.id, operation) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let align = if tensor.stored_dtype == StoredDType::Bf16 {
            2
        } else {
            4
        };
        if weight_view.device_id() != device
            || weight_view.length() != tensor.byte_len
            || !weight_view.offset().is_multiple_of(align)
        {
            return Err(RuntimeError::NormalizationContract { operation });
        }
        let (_, _, output_bytes) = match activation_view_1d(
            &self.activation_store,
            activation,
            Some(plan.hidden_size()),
            device,
            || RuntimeError::NormalizationContract { operation },
            |source| RuntimeError::NormalizationBackend {
                operation,
                phase: NumericalExecutionOperation::Execute,
                source,
            },
        ) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        Ok(CheckedFinalNormalization {
            input: activation,
            group,
            tensor: tensor.id,
            dtype: tensor.stored_dtype,
            plan,
            output_bytes,
        })
    }
}

impl<B: ResidualExecutionBackend> Runtime<B> {
    pub fn execute_residual_scheduler_action(
        &mut self,
        action: SchedulerAction,
    ) -> Result<SchedulerActionOutcome, RuntimeError> {
        match action {
            action @ (SchedulerAction::EnsureHost { .. }
            | SchedulerAction::EnsureDevice { .. }
            | SchedulerAction::PrepareSelectedGroup { .. }
            | SchedulerAction::ExecuteRouted { .. }) => self.execute_scheduler_action(action),
            SchedulerAction::Execute {
                operation_index,
                input,
            } => {
                let mut exec_ns = 0_u128;
                let mut sync_ns = 0_u128;
                let mut saturated = false;
                self.execute_residual_measured(
                    operation_index,
                    input,
                    &mut exec_ns,
                    &mut sync_ns,
                    &mut saturated,
                )
            }
        }
    }

    fn execute_residual_measured(
        &mut self,
        operation: usize,
        input: OperationInput,
        execution_nanoseconds: &mut u128,
        synchronization_nanoseconds: &mut u128,
        measurement_saturated: &mut bool,
    ) -> Result<SchedulerActionOutcome, RuntimeError> {
        let checked = match self.validate_residual(operation, input) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let execution = input.execution();
        let activation = match self.activation_store.reserve(checked.output_bytes) {
            Ok(value) => value,
            Err(ActivationStoreError::CapacityExceeded { .. }) => {
                return Err(RuntimeError::InsufficientActivationCapacity {
                    required: checked.output_bytes,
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
        let allocation = match self
            .device_memory
            .allocate_device_bytes(checked.output_bytes)
        {
            Ok(value) => value,
            Err(source) => {
                return Err(cancel_activation_reservation(
                    &mut self.activation_store,
                    activation,
                    RuntimeError::ActivationAllocation { activation, source },
                ));
            }
        };
        let device = self.device_memory.device().id();
        let mut staged = StagedDeviceActivation::new(
            activation,
            StoredDType::F32,
            vec![1, checked.hidden_size],
            checked.output_bytes,
            device,
            DeviceActivationSpan::new(0, 0, checked.output_bytes),
        );
        staged.push_allocation(allocation, checked.output_bytes);
        let step_result = self.run_staged_residual(
            operation,
            &checked,
            &mut staged,
            execution_nanoseconds,
            synchronization_nanoseconds,
            measurement_saturated,
        );
        match step_result {
            Ok(()) => {}
            Err(primary) => {
                return Err(cleanup_staged_activation(
                    &mut self.activation_store,
                    &mut self.device_memory,
                    activation,
                    staged,
                    primary,
                    execution,
                    operation,
                ));
            }
        }
        match self.activation_store.commit(activation, staged) {
            Ok(()) => {}
            Err(failure) => {
                let (source, staged) = failure.into_parts();
                return Err(cleanup_staged_activation(
                    &mut self.activation_store,
                    &mut self.device_memory,
                    activation,
                    staged,
                    RuntimeError::ActivationStore { activation, source },
                    execution,
                    operation,
                ));
            }
        }
        Ok(SchedulerActionOutcome::Executed {
            operation_index: operation,
            activation,
            logical_dtype: StoredDType::F32,
            shape: [1, checked.hidden_size],
            byte_len: checked.output_bytes,
        })
    }

    fn run_staged_residual(
        &mut self,
        operation: usize,
        checked: &CheckedResidual,
        staged: &mut StagedDeviceActivation<B::Allocation>,
        execution_nanoseconds: &mut u128,
        synchronization_nanoseconds: &mut u128,
        measurement_saturated: &mut bool,
    ) -> Result<(), RuntimeError> {
        let device = self.device_memory.device().id();
        let (left_view, _, _) = match activation_view_1d(
            &self.activation_store,
            checked.left,
            Some(checked.hidden_size),
            device,
            || RuntimeError::ResidualContract { operation },
            |source| RuntimeError::ResidualBackend {
                operation,
                phase: NumericalExecutionOperation::Execute,
                source,
            },
        ) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let (right_view, _, _) = match activation_view_1d(
            &self.activation_store,
            checked.right,
            Some(checked.hidden_size),
            device,
            || RuntimeError::ResidualContract { operation },
            |source| RuntimeError::ResidualBackend {
                operation,
                phase: NumericalExecutionOperation::Execute,
                source,
            },
        ) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let output_allocation = match staged.allocation_mut(0) {
            Some(value) => value,
            None => return Err(RuntimeError::ResidualContract { operation }),
        };
        let output_view =
            match DeviceAllocationViewMut::new(output_allocation, 0, checked.output_bytes) {
                Ok(value) => value,
                Err(source) => {
                    return Err(RuntimeError::ResidualBackend {
                        operation,
                        phase: NumericalExecutionOperation::Execute,
                        source,
                    });
                }
            };
        let started = Instant::now();
        let exec = self.device_memory.execute_residual_add(
            left_view,
            right_view,
            checked.hidden_size,
            output_view,
        );
        crate::observability::add_time(
            execution_nanoseconds,
            started.elapsed().as_nanos(),
            measurement_saturated,
        );
        match exec {
            Ok(()) => {}
            Err(source) => {
                return Err(RuntimeError::ResidualBackend {
                    operation,
                    phase: NumericalExecutionOperation::Execute,
                    source,
                });
            }
        }
        let started = Instant::now();
        let sync = self.device_memory.synchronize_residual();
        crate::observability::add_time(
            synchronization_nanoseconds,
            started.elapsed().as_nanos(),
            measurement_saturated,
        );
        match sync {
            Ok(()) => Ok(()),
            Err(source) => Err(RuntimeError::ResidualBackend {
                operation,
                phase: NumericalExecutionOperation::Synchronize,
                source,
            }),
        }
    }
}

impl<B: RmsNormalizationExecutionBackend + Bf16RoundingExecutionBackend> Runtime<B> {
    pub fn execute_final_normalization_scheduler_action(
        &mut self,
        action: SchedulerAction,
    ) -> Result<SchedulerActionOutcome, RuntimeError> {
        match action {
            action @ (SchedulerAction::EnsureHost { .. }
            | SchedulerAction::EnsureDevice { .. }
            | SchedulerAction::PrepareSelectedGroup { .. }
            | SchedulerAction::ExecuteRouted { .. }) => self.execute_scheduler_action(action),
            SchedulerAction::Execute {
                operation_index,
                input,
            } => {
                let mut exec_ns = 0_u128;
                let mut sync_ns = 0_u128;
                let mut saturated = false;
                self.execute_final_normalization_measured(
                    operation_index,
                    input,
                    &mut exec_ns,
                    &mut sync_ns,
                    &mut saturated,
                )
            }
        }
    }

    fn execute_final_normalization_measured(
        &mut self,
        operation: usize,
        input: OperationInput,
        execution_nanoseconds: &mut u128,
        synchronization_nanoseconds: &mut u128,
        measurement_saturated: &mut bool,
    ) -> Result<SchedulerActionOutcome, RuntimeError> {
        let checked = match self.validate_final_normalization(operation, input) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let execution = input.execution();
        let activation = match self.activation_store.reserve(checked.output_bytes) {
            Ok(value) => value,
            Err(ActivationStoreError::CapacityExceeded { .. }) => {
                return Err(RuntimeError::InsufficientActivationCapacity {
                    required: checked.output_bytes,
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
        let allocation = match self
            .device_memory
            .allocate_device_bytes(checked.output_bytes)
        {
            Ok(value) => value,
            Err(source) => {
                return Err(cancel_activation_reservation(
                    &mut self.activation_store,
                    activation,
                    RuntimeError::ActivationAllocation { activation, source },
                ));
            }
        };
        let device = self.device_memory.device().id();
        let mut staged = StagedDeviceActivation::new(
            activation,
            StoredDType::F32,
            vec![1, checked.plan.hidden_size()],
            checked.output_bytes,
            device,
            DeviceActivationSpan::new(0, 0, checked.output_bytes),
        );
        staged.push_allocation(allocation, checked.output_bytes);
        let step_result = self.run_staged_final_normalization(
            operation,
            &checked,
            &mut staged,
            execution_nanoseconds,
            synchronization_nanoseconds,
            measurement_saturated,
        );
        match step_result {
            Ok(()) => {}
            Err(primary) => {
                return Err(cleanup_staged_activation(
                    &mut self.activation_store,
                    &mut self.device_memory,
                    activation,
                    staged,
                    primary,
                    execution,
                    operation,
                ));
            }
        }
        match self.activation_store.commit(activation, staged) {
            Ok(()) => {}
            Err(failure) => {
                let (source, staged) = failure.into_parts();
                return Err(cleanup_staged_activation(
                    &mut self.activation_store,
                    &mut self.device_memory,
                    activation,
                    staged,
                    RuntimeError::ActivationStore { activation, source },
                    execution,
                    operation,
                ));
            }
        }
        Ok(SchedulerActionOutcome::Executed {
            operation_index: operation,
            activation,
            logical_dtype: StoredDType::F32,
            shape: [1, checked.plan.hidden_size()],
            byte_len: checked.output_bytes,
        })
    }

    fn run_staged_final_normalization(
        &mut self,
        operation: usize,
        checked: &CheckedFinalNormalization,
        staged: &mut StagedDeviceActivation<B::Allocation>,
        execution_nanoseconds: &mut u128,
        synchronization_nanoseconds: &mut u128,
        measurement_saturated: &mut bool,
    ) -> Result<(), RuntimeError> {
        let device = self.device_memory.device().id();
        let (input_view, _, _) = match activation_view_1d(
            &self.activation_store,
            checked.input,
            Some(checked.plan.hidden_size()),
            device,
            || RuntimeError::NormalizationContract { operation },
            |source| RuntimeError::NormalizationBackend {
                operation,
                phase: NumericalExecutionOperation::Execute,
                source,
            },
        ) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let weight_view =
            match weight_view_1d(&self.device_store, checked.group, checked.tensor, operation) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
        let output_allocation = match staged.allocation_mut(0) {
            Some(value) => value,
            None => return Err(RuntimeError::NormalizationContract { operation }),
        };
        let output_view =
            match DeviceAllocationViewMut::new(output_allocation, 0, checked.output_bytes) {
                Ok(value) => value,
                Err(source) => {
                    return Err(RuntimeError::NormalizationBackend {
                        operation,
                        phase: NumericalExecutionOperation::Execute,
                        source,
                    });
                }
            };
        let started = Instant::now();
        let exec = self.device_memory.execute_rms_normalization(
            input_view,
            weight_view,
            checked.plan.hidden_size(),
            checked.dtype,
            checked.plan.epsilon(),
            output_view,
        );
        crate::observability::add_time(
            execution_nanoseconds,
            started.elapsed().as_nanos(),
            measurement_saturated,
        );
        match exec {
            Ok(()) => {}
            Err(source) => {
                return Err(RuntimeError::NormalizationBackend {
                    operation,
                    phase: NumericalExecutionOperation::Execute,
                    source,
                });
            }
        }
        let started = Instant::now();
        let sync = self.device_memory.synchronize_rms_normalization();
        crate::observability::add_time(
            synchronization_nanoseconds,
            started.elapsed().as_nanos(),
            measurement_saturated,
        );
        match sync {
            Ok(()) => {}
            Err(source) => {
                return Err(RuntimeError::NormalizationBackend {
                    operation,
                    phase: NumericalExecutionOperation::Synchronize,
                    source,
                });
            }
        }
        // The reference returns BF16 from the final RMS norm.
        if !self.rounds_to_bf16() {
            return Ok(());
        }
        let allocation = match staged.allocation_mut(0) {
            Some(value) => value,
            None => return Err(RuntimeError::NormalizationContract { operation }),
        };
        let mut timing = Timing {
            execution: execution_nanoseconds,
            synchronization: synchronization_nanoseconds,
            saturated: measurement_saturated,
        };
        match round_bf16_in_place(
            &mut self.device_memory,
            allocation,
            0,
            checked.plan.hidden_size(),
            &mut timing,
        ) {
            Ok(()) => Ok(()),
            Err(failure) => {
                let (phase, source) = failure.into_parts();
                Err(RuntimeError::NormalizationBackend {
                    operation,
                    phase,
                    source,
                })
            }
        }
    }
}

impl<B> Runtime<B>
where
    B: EmbeddingExecutionBackend
        + LinearExecutionBackend
        + RmsNormalizationExecutionBackend
        + RotaryExecutionBackend
        + SingleTokenAttentionExecutionBackend
        + ResidualExecutionBackend
        + RouterScoreReadbackBackend
        + SiluExecutionBackend
        + MultiplyExecutionBackend
        + ScaleExecutionBackend
        + PackedF4ExecutionBackend
        + HyperConnectionExecutionBackend
        + BlockScaledFp8LinearBackend
        + UnweightedRmsNormalizationExecutionBackend
        + TailRotaryExecutionBackend
        + SinkAttentionExecutionBackend
        + ActivationQuantizationExecutionBackend
        + KvFakeQuantizationExecutionBackend
        + Bf16RoundingExecutionBackend
        + BoundedF32ReadbackBackend,
{
    pub fn execute_single_token_forward(
        &mut self,
        execution: ExecutionContext,
    ) -> Result<ForwardOutcome, RuntimeError> {
        let mut token = TokenExecution::new(execution);
        let before_activation_quarantine = self.activation_store.quarantined_bytes();
        let before_weight_quarantine = self.device_store.quarantined_bytes();
        // Four fixed ownership slots. Single-stream plans use three: current,
        // next and the residual output. Hyper-connection plans use all four:
        // streams, coefficients, mixed row / sublayer output, and the next
        // streams or sublayer output, because streams, coefficients, sublayer
        // output and new streams are all live while StreamCombine retires.
        // Every live activation enters exactly one slot before retirement can
        // fail, so the outer failure drain remains the sole cleanup owner.
        let mut slots = [None; 4];
        let result = self.run_forward_plan(execution, &mut token, &mut slots);
        match result {
            Ok((logits, selected_token)) => {
                let summary = token.finish();
                Ok(ForwardOutcome {
                    logits,
                    selected_token,
                    summary,
                })
            }
            Err(primary) => {
                token.summary.failed = true;
                let error = match self.drain_forward_slots(&mut slots, Some(primary), &mut token) {
                    Some(combined) => combined,
                    None => RuntimeError::ForwardContract,
                };
                let current_activation_quarantine = self
                    .activation_store
                    .quarantined_bytes()
                    .saturating_sub(before_activation_quarantine);
                let current_weight_quarantine = self
                    .device_store
                    .quarantined_bytes()
                    .saturating_sub(before_weight_quarantine);
                let total_quarantined =
                    current_activation_quarantine.saturating_add(current_weight_quarantine);
                if total_quarantined > token.summary.quarantined_bytes {
                    let delta = total_quarantined - token.summary.quarantined_bytes;
                    token.quarantine(delta);
                }
                let _summary = token.finish();
                Err(error)
            }
        }
    }

    fn drain_forward_slots(
        &mut self,
        slots: &mut [Option<ActivationId>; 4],
        mut primary: Option<RuntimeError>,
        token: &mut TokenExecution,
    ) -> Option<RuntimeError> {
        for slot in slots {
            if let Some(id) = slot.take() {
                match self.evict_activation(id) {
                    Ok(_) => token.cleanup(CleanupStatus::Released),
                    Err(secondary) => {
                        token.cleanup(CleanupStatus::Failed);
                        primary = Some(match primary {
                            Some(first) => RuntimeError::ForwardCleanup {
                                primary: Box::new(first),
                                secondary: Box::new(secondary),
                            },
                            None => secondary,
                        });
                    }
                }
            }
        }
        primary
    }

    fn retire_forward_slot(
        &mut self,
        slots: &mut [Option<ActivationId>; 4],
        index: usize,
        token: &mut TokenExecution,
    ) -> Result<(), RuntimeError> {
        match slots[index].take() {
            Some(id) => match self.evict_activation(id) {
                Ok(_) => {
                    token.cleanup(CleanupStatus::Released);
                    Ok(())
                }
                Err(error) => {
                    token.cleanup(CleanupStatus::Failed);
                    Err(error)
                }
            },
            None => Ok(()),
        }
    }

    fn prepare_action_measured(
        &mut self,
        action: SchedulerAction,
        token: &mut TokenExecution,
    ) -> Result<(), RuntimeError> {
        let mut measurements = PreparationMeasurements::default();
        let before_quarantine = self.device_store.quarantined_bytes();
        let result = match action {
            SchedulerAction::EnsureHost {
                group,
                operation_index,
                execution,
            } => {
                let started = Instant::now();
                let outcome = self.ensure_host_group_measured(
                    group,
                    operation_index,
                    execution,
                    &mut measurements,
                );
                crate::observability::add_time(
                    &mut measurements.preparation_nanoseconds,
                    started.elapsed().as_nanos(),
                    &mut measurements.measurement_saturated,
                );
                outcome.map(|_| ())
            }
            SchedulerAction::EnsureDevice {
                group,
                operation_index,
                execution,
            } => {
                let started = Instant::now();
                let before_sync = measurements.synchronization_nanoseconds;
                let outcome = self.ensure_device_group_measured(
                    group,
                    operation_index,
                    execution,
                    &mut measurements,
                );
                crate::observability::add_time(
                    &mut measurements.preparation_nanoseconds,
                    started
                        .elapsed()
                        .as_nanos()
                        .saturating_sub(measurements.synchronization_nanoseconds - before_sync),
                    &mut measurements.measurement_saturated,
                );
                outcome.map(|_| ())
            }
            _ => Err(RuntimeError::ForwardContract),
        };
        token.record_preparation(measurements);
        let quarantined = self
            .device_store
            .quarantined_bytes()
            .saturating_sub(before_quarantine);
        token.quarantine(quarantined);
        result
    }

    fn run_forward_plan(
        &mut self,
        execution: ExecutionContext,
        token: &mut TokenExecution,
        slots: &mut [Option<ActivationId>; 4],
    ) -> Result<(ActivationId, TokenId), RuntimeError> {
        let operation_count = self.plan.operations().len();
        if operation_count == 0 {
            return Err(RuntimeError::ForwardContract);
        }
        let mut index = 0_usize;
        while index < operation_count {
            let kind = match self.plan.operations().get(index) {
                Some(operation) => operation.kind().clone(),
                None => return Err(RuntimeError::ForwardContract),
            };
            match kind {
                OperationKind::Embedding => {
                    if index != 0 || slots[0].is_some() || slots[1].is_some() {
                        return Err(RuntimeError::ForwardContract);
                    }
                    let actions = match self.next_actions(
                        index,
                        Some(OperationInput::Token { execution }),
                        None,
                    ) {
                        Ok(value) => value,
                        Err(error) => return Err(error),
                    };
                    let mut output = None;
                    for action in actions {
                        match action {
                            SchedulerAction::EnsureHost { .. }
                            | SchedulerAction::EnsureDevice { .. } => {
                                match self.prepare_action_measured(action, token) {
                                    Ok(()) => {}
                                    Err(error) => return Err(error),
                                }
                            }
                            SchedulerAction::Execute { .. } => {
                                let mut measurements =
                                    crate::observability::ExecutionMeasurements::default();
                                let res = self.execute_embedding_scheduler_action_measured(
                                    action,
                                    &mut measurements,
                                );
                                token.record_execution(measurements);
                                match res {
                                    Ok(SchedulerActionOutcome::Executed { activation, .. }) => {
                                        output = Some(activation);
                                    }
                                    Ok(_) => return Err(RuntimeError::ForwardContract),
                                    Err(error) => return Err(error),
                                }
                            }
                            _ => return Err(RuntimeError::ForwardContract),
                        }
                    }
                    slots[0] = match output {
                        Some(value) => Some(value),
                        None => return Err(RuntimeError::ForwardContract),
                    };
                    index += 1;
                }
                OperationKind::Attention { .. } => {
                    if slots[1].is_some() {
                        // Hyper-connection data flow: the mixed row (slot 2) is
                        // the sublayer input; streams and coefficients stay live.
                        let current = match (slots[0], slots[1], slots[2], slots[3]) {
                            (Some(_), Some(_), Some(mixed), None) => mixed,
                            _ => return Err(RuntimeError::ForwardContract),
                        };
                        let output =
                            match self.run_attention_operation(index, current, execution, token) {
                                Ok(value) => value,
                                Err(error) => return Err(error),
                            };
                        slots[3] = Some(output);
                        match self.retire_forward_slot(slots, 2, token) {
                            Ok(()) => {}
                            Err(error) => return Err(error),
                        }
                        slots[2] = slots[3].take();
                        index += 1;
                        continue;
                    }
                    // Without streams the attention output replaces the hidden row,
                    // which is only correct when the attention adds its own residual.
                    // A latent-sink attention has none: the stream operations own it.
                    if let Some(AttentionPlan::LatentSink(_)) = self
                        .plan
                        .operations()
                        .get(index)
                        .and_then(|operation| operation.attention())
                    {
                        return Err(RuntimeError::SublayerRequiresHyperConnection {
                            operation: index,
                        });
                    }
                    let current = match slots[0] {
                        Some(value) if slots[1].is_none() => value,
                        _ => return Err(RuntimeError::ForwardContract),
                    };
                    let next_activation =
                        match self.run_attention_operation(index, current, execution, token) {
                            Ok(value) => value,
                            Err(error) => return Err(error),
                        };
                    slots[1] = Some(next_activation);
                    match self.retire_forward_slot(slots, 0, token) {
                        Ok(()) => {}
                        Err(error) => return Err(error),
                    }
                    slots[0] = slots[1].take();
                    index += 1;
                }
                OperationKind::StreamMix { .. } => {
                    let streams = match (slots[0], slots[1], slots[2], slots[3]) {
                        (Some(value), None, None, None) => value,
                        _ => return Err(RuntimeError::ForwardContract),
                    };
                    let outcome = match self.run_stream_operation(
                        index,
                        OperationInput::Activation {
                            execution,
                            activation: streams,
                        },
                        token,
                    ) {
                        Ok(value) => value,
                        Err(error) => return Err(error),
                    };
                    match outcome {
                        SchedulerActionOutcome::StreamMixed {
                            mixed,
                            coefficients,
                            ..
                        } => {
                            slots[1] = Some(coefficients);
                            slots[2] = Some(mixed);
                        }
                        _ => return Err(RuntimeError::ForwardContract),
                    }
                    index += 1;
                }
                OperationKind::StreamCombine { .. } => {
                    let (streams, coefficients, sublayer) =
                        match (slots[0], slots[1], slots[2], slots[3]) {
                            (Some(a), Some(b), Some(c), None) => (a, b, c),
                            _ => return Err(RuntimeError::ForwardContract),
                        };
                    let outcome = match self.run_stream_operation(
                        index,
                        OperationInput::StreamCombine {
                            execution,
                            streams,
                            coefficients,
                            sublayer,
                        },
                        token,
                    ) {
                        Ok(value) => value,
                        Err(error) => return Err(error),
                    };
                    match outcome {
                        SchedulerActionOutcome::Executed { activation, .. } => {
                            slots[3] = Some(activation);
                        }
                        _ => return Err(RuntimeError::ForwardContract),
                    }
                    // Every input is retired at its last use; each activation
                    // owns exactly one slot, so a failure is drained once.
                    for slot_index in [2, 1, 0] {
                        match self.retire_forward_slot(slots, slot_index, token) {
                            Ok(()) => {}
                            Err(error) => return Err(error),
                        }
                    }
                    slots[0] = slots[3].take();
                    index += 1;
                }
                OperationKind::StreamCollapse => {
                    let streams = match (slots[0], slots[1], slots[2], slots[3]) {
                        (Some(value), None, None, None) => value,
                        _ => return Err(RuntimeError::ForwardContract),
                    };
                    let outcome = match self.run_stream_operation(
                        index,
                        OperationInput::Activation {
                            execution,
                            activation: streams,
                        },
                        token,
                    ) {
                        Ok(value) => value,
                        Err(error) => return Err(error),
                    };
                    match outcome {
                        SchedulerActionOutcome::Executed { activation, .. } => {
                            slots[1] = Some(activation);
                        }
                        _ => return Err(RuntimeError::ForwardContract),
                    }
                    match self.retire_forward_slot(slots, 0, token) {
                        Ok(()) => {}
                        Err(error) => return Err(error),
                    }
                    slots[0] = slots[1].take();
                    index += 1;
                }
                OperationKind::Routing { layer } => {
                    let hyper_connection = slots[1].is_some();
                    let current = if hyper_connection {
                        match (slots[0], slots[2], slots[3]) {
                            (Some(_), Some(mixed), None) => mixed,
                            _ => return Err(RuntimeError::ForwardContract),
                        }
                    } else {
                        match slots[0] {
                            Some(value) if slots[1].is_none() => value,
                            _ => return Err(RuntimeError::ForwardContract),
                        }
                    };
                    let routed_index = match index.checked_add(1) {
                        Some(value) if value < operation_count => value,
                        _ => return Err(RuntimeError::ForwardContract),
                    };
                    match self.plan.operations().get(routed_index) {
                        Some(op) if op.kind() == &OperationKind::SparseExperts { layer } => {}
                        _ => return Err(RuntimeError::ForwardContract),
                    }
                    let (_, outcome) =
                        match token.route_and_execute(self, index, routed_index, current) {
                            Ok(value) => value,
                            Err(error) => return Err(error),
                        };
                    let expert_output = match outcome {
                        SchedulerActionOutcome::Executed { activation, .. } => activation,
                        _ => return Err(RuntimeError::ForwardContract),
                    };
                    if hyper_connection {
                        slots[3] = Some(expert_output);
                        match self.retire_forward_slot(slots, 2, token) {
                            Ok(()) => {}
                            Err(error) => return Err(error),
                        }
                        slots[2] = slots[3].take();
                    } else {
                        slots[1] = Some(expert_output);
                    }
                    index = match routed_index.checked_add(1) {
                        Some(value) => value,
                        None => return Err(RuntimeError::ForwardContract),
                    };
                }
                OperationKind::SparseExperts { .. } => {
                    return Err(RuntimeError::ForwardContract);
                }
                OperationKind::Residual { .. } => {
                    let (left, right) = match (slots[0], slots[1]) {
                        (Some(left), Some(right)) => (left, right),
                        _ => return Err(RuntimeError::ForwardContract),
                    };
                    let actions = match self.next_actions(
                        index,
                        Some(OperationInput::Residual {
                            execution,
                            left,
                            right,
                        }),
                        None,
                    ) {
                        Ok(value) => value,
                        Err(error) => return Err(error),
                    };
                    let mut output = None;
                    for action in actions {
                        match action {
                            SchedulerAction::Execute {
                                operation_index,
                                input,
                            } => {
                                let res = self.execute_residual_measured(
                                    operation_index,
                                    input,
                                    &mut token.summary.execution_nanoseconds,
                                    &mut token.summary.synchronization_nanoseconds,
                                    &mut token.summary.measurement_saturated,
                                );
                                match res {
                                    Ok(SchedulerActionOutcome::Executed { activation, .. }) => {
                                        output = Some(activation);
                                    }
                                    Ok(_) => return Err(RuntimeError::ForwardContract),
                                    Err(error) => return Err(error),
                                }
                            }
                            _ => return Err(RuntimeError::ForwardContract),
                        }
                    }
                    let residual_activation = match output {
                        Some(value) => value,
                        None => return Err(RuntimeError::ForwardContract),
                    };
                    slots[2] = Some(residual_activation);
                    for slot_index in [1, 0] {
                        match self.retire_forward_slot(slots, slot_index, token) {
                            Ok(()) => {}
                            Err(error) => return Err(error),
                        }
                    }
                    slots[0] = slots[2].take();
                    index += 1;
                }
                OperationKind::FinalNormalization => {
                    let current = match slots[0] {
                        Some(value) if slots[1].is_none() => value,
                        _ => return Err(RuntimeError::ForwardContract),
                    };
                    let actions = match self.next_actions(
                        index,
                        Some(OperationInput::Activation {
                            execution,
                            activation: current,
                        }),
                        None,
                    ) {
                        Ok(value) => value,
                        Err(error) => return Err(error),
                    };
                    let mut output = None;
                    for action in actions {
                        match action {
                            SchedulerAction::EnsureHost { .. }
                            | SchedulerAction::EnsureDevice { .. } => {
                                match self.prepare_action_measured(action, token) {
                                    Ok(()) => {}
                                    Err(error) => return Err(error),
                                }
                            }
                            SchedulerAction::Execute {
                                operation_index,
                                input,
                            } => {
                                let res = self.execute_final_normalization_measured(
                                    operation_index,
                                    input,
                                    &mut token.summary.execution_nanoseconds,
                                    &mut token.summary.synchronization_nanoseconds,
                                    &mut token.summary.measurement_saturated,
                                );
                                match res {
                                    Ok(SchedulerActionOutcome::Executed { activation, .. }) => {
                                        output = Some(activation);
                                    }
                                    Ok(_) => return Err(RuntimeError::ForwardContract),
                                    Err(error) => return Err(error),
                                }
                            }
                            _ => return Err(RuntimeError::ForwardContract),
                        }
                    }
                    let norm_activation = match output {
                        Some(value) => value,
                        None => return Err(RuntimeError::ForwardContract),
                    };
                    slots[1] = Some(norm_activation);
                    match self.retire_forward_slot(slots, 0, token) {
                        Ok(()) => {}
                        Err(error) => return Err(error),
                    }
                    slots[0] = slots[1].take();
                    index += 1;
                }
                OperationKind::LanguageModelHead => {
                    if index + 1 != operation_count {
                        return Err(RuntimeError::ForwardContract);
                    }
                    let current = match slots[0] {
                        Some(value) if slots[1].is_none() => value,
                        _ => return Err(RuntimeError::ForwardContract),
                    };
                    let actions = match self.next_actions(
                        index,
                        Some(OperationInput::Activation {
                            execution,
                            activation: current,
                        }),
                        None,
                    ) {
                        Ok(value) => value,
                        Err(error) => return Err(error),
                    };
                    let mut output = None;
                    let mut vocabulary = 0_u64;
                    for action in actions {
                        match action {
                            SchedulerAction::EnsureHost { .. }
                            | SchedulerAction::EnsureDevice { .. } => {
                                match self.prepare_action_measured(action, token) {
                                    Ok(()) => {}
                                    Err(error) => return Err(error),
                                }
                            }
                            SchedulerAction::Execute { .. } => {
                                let mut measurements =
                                    crate::observability::ExecutionMeasurements::default();
                                let res = self.execute_linear_scheduler_action_measured(
                                    action,
                                    &mut measurements,
                                );
                                token.record_execution(measurements);
                                match res {
                                    Ok(SchedulerActionOutcome::Executed {
                                        activation,
                                        shape,
                                        ..
                                    }) => {
                                        vocabulary = shape[1];
                                        output = Some(activation);
                                    }
                                    Ok(_) => return Err(RuntimeError::ForwardContract),
                                    Err(error) => return Err(error),
                                }
                            }
                            _ => return Err(RuntimeError::ForwardContract),
                        }
                    }
                    let logits_activation = match output {
                        Some(value) => value,
                        None => return Err(RuntimeError::ForwardContract),
                    };
                    slots[1] = Some(logits_activation);
                    match self.retire_forward_slot(slots, 0, token) {
                        Ok(()) => {}
                        Err(error) => return Err(error),
                    }
                    slots[0] = slots[1].take();
                    let selected_token = match self.read_and_select_logits(
                        index,
                        logits_activation,
                        vocabulary,
                        token,
                    ) {
                        Ok(value) => value,
                        Err(error) => return Err(error),
                    };
                    slots[0] = None;
                    return Ok((logits_activation, selected_token));
                }
            }
        }
        Err(RuntimeError::ForwardContract)
    }

    fn run_attention_operation(
        &mut self,
        index: usize,
        current: ActivationId,
        execution: ExecutionContext,
        token: &mut TokenExecution,
    ) -> Result<ActivationId, RuntimeError> {
        let actions = match self.next_actions(
            index,
            Some(OperationInput::Activation {
                execution,
                activation: current,
            }),
            None,
        ) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let mut output = None;
        for action in actions {
            match action {
                SchedulerAction::EnsureHost { .. } | SchedulerAction::EnsureDevice { .. } => {
                    match self.prepare_action_measured(action, token) {
                        Ok(()) => {}
                        Err(error) => return Err(error),
                    }
                }
                SchedulerAction::Execute { .. } => {
                    let mut measurements = crate::observability::ExecutionMeasurements::default();
                    let res =
                        self.execute_attention_scheduler_action_measured(action, &mut measurements);
                    token.record_execution(measurements);
                    match res {
                        Ok(SchedulerActionOutcome::Executed { activation, .. }) => {
                            output = Some(activation);
                        }
                        Ok(_) => return Err(RuntimeError::ForwardContract),
                        Err(error) => return Err(error),
                    }
                }
                _ => return Err(RuntimeError::ForwardContract),
            }
        }
        match output {
            Some(value) => Ok(value),
            None => Err(RuntimeError::ForwardContract),
        }
    }

    fn run_stream_operation(
        &mut self,
        index: usize,
        input: OperationInput,
        token: &mut TokenExecution,
    ) -> Result<SchedulerActionOutcome, RuntimeError> {
        let actions = match self.next_actions(index, Some(input), None) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let mut outcome = None;
        for action in actions {
            match action {
                SchedulerAction::EnsureHost { .. } | SchedulerAction::EnsureDevice { .. } => {
                    match self.prepare_action_measured(action, token) {
                        Ok(()) => {}
                        Err(error) => return Err(error),
                    }
                }
                SchedulerAction::Execute {
                    operation_index,
                    input,
                } => {
                    let res = self.execute_stream_measured(
                        operation_index,
                        input,
                        &mut token.summary.execution_nanoseconds,
                        &mut token.summary.synchronization_nanoseconds,
                        &mut token.summary.measurement_saturated,
                    );
                    match res {
                        Ok(value) => outcome = Some(value),
                        Err(error) => return Err(error),
                    }
                }
                _ => return Err(RuntimeError::ForwardContract),
            }
        }
        match outcome {
            Some(value) => Ok(value),
            None => Err(RuntimeError::ForwardContract),
        }
    }

    fn read_and_select_logits(
        &mut self,
        operation: usize,
        logits_id: ActivationId,
        vocabulary: u64,
        token: &mut TokenExecution,
    ) -> Result<TokenId, RuntimeError> {
        let count = match usize::try_from(vocabulary) {
            Ok(value) if value != 0 => value,
            _ => return Err(RuntimeError::ForwardContract),
        };
        let mut host_logits = Vec::new();
        match host_logits.try_reserve_exact(count) {
            Ok(()) => {}
            Err(source) => return Err(RuntimeError::LogitsHostAllocation { source }),
        }
        host_logits.resize(count, 0.0_f32);
        let device = self.device_memory.device().id();
        let (view, _, bytes) = match activation_view_1d(
            &self.activation_store,
            logits_id,
            Some(vocabulary),
            device,
            || RuntimeError::ForwardContract,
            |source| RuntimeError::LogitsReadback { operation, source },
        ) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        crate::observability::add(
            &mut token.summary.logits_readback_bytes_attempted,
            bytes,
            &mut token.summary.measurement_saturated,
        );
        let started = Instant::now();
        let copy = self.device_memory.read_f32_slice(view, &mut host_logits);
        crate::observability::add_time(
            &mut token.summary.logits_readback_nanoseconds,
            started.elapsed().as_nanos(),
            &mut token.summary.measurement_saturated,
        );
        match copy {
            Ok(()) => {}
            Err(source) => return Err(RuntimeError::LogitsReadback { operation, source }),
        }
        let started = Instant::now();
        let sync = self.device_memory.synchronize_f32_readback();
        crate::observability::add_time(
            &mut token.summary.synchronization_nanoseconds,
            started.elapsed().as_nanos(),
            &mut token.summary.measurement_saturated,
        );
        match sync {
            Ok(()) => crate::observability::add(
                &mut token.summary.logits_readback_bytes,
                bytes,
                &mut token.summary.measurement_saturated,
            ),
            Err(source) => {
                crate::observability::add(
                    &mut token.summary.logits_readback_bytes_uncertain,
                    bytes,
                    &mut token.summary.measurement_saturated,
                );
                return Err(RuntimeError::LogitsReadback { operation, source });
            }
        }
        select_next_token(&host_logits)
    }
}

use super::*;
use crate::LinearContract;
use atlas_backend::{LinearExecutionBackend, LinearExecutionOperation, LinearGeometry};
mod linear_operation;

pub(super) struct CheckedLinear {
    pub(super) input: ActivationId,
    pub(super) group: WeightGroupId,
    pub(super) tensor: TensorId,
    pub(super) columns: u64,
    pub(super) rows: u64,
    pub(super) dtype: StoredDType,
    pub(super) output_bytes: u64,
}

impl<B: DeviceMemoryBackend> Runtime<B> {
    pub(super) fn validate_linear(
        &self,
        operation_index: usize,
        input: OperationInput,
    ) -> Result<CheckedLinear, RuntimeError> {
        let invalid = |contract| RuntimeError::LinearContract {
            operation: operation_index,
            contract,
        };
        let operation = match self.plan.operations().get(operation_index) {
            Some(value) => value,
            None => {
                return Err(RuntimeError::Scheduler(
                    crate::SchedulerError::UnknownOperation { operation_index },
                ));
            }
        };
        if !matches!(
            operation.kind(),
            OperationKind::LanguageModelHead | OperationKind::Routing { .. }
        ) {
            return Err(RuntimeError::UnsupportedOperation {
                operation: operation_index,
                kind: operation.kind().clone(),
            });
        }
        let input = match input {
            OperationInput::Activation { activation, .. } => activation,
            _ => return Err(invalid(LinearContract::InputKind)),
        };
        if operation.routed_weight_groups().is_some() {
            return Err(invalid(LinearContract::RoutedGroups));
        }
        let mut groups = operation.required_weight_groups();
        let group = match groups.next() {
            Some(value) if groups.next().is_none() => value,
            _ => return Err(invalid(LinearContract::GroupCount)),
        };
        let expected = match self.weights.expected_groups.get(&group) {
            Some(value) => value,
            None => return Err(RuntimeError::UnknownWeightGroup { group }),
        };
        let group_kind = match operation.kind() {
            OperationKind::Routing { layer } => {
                match operation.routing() {
                    Some(
                        atlas_core::RoutingPlan::Dense(_)
                        | atlas_core::RoutingPlan::Scored(_)
                        | atlas_core::RoutingPlan::Hashed(_),
                    ) => {}
                    _ => {
                        return Err(RuntimeError::RoutingContract {
                            operation: operation_index,
                        });
                    }
                }
                WeightGroupKind::Router { layer: *layer }
            }
            _ => WeightGroupKind::LanguageModelHead,
        };
        if expected.kind != group_kind {
            return Err(invalid(LinearContract::GroupKind));
        }
        // A scored or hashed router group also holds its selection bias or hash
        // table; those are host-side selection inputs, not linear operands.
        let selection_members = matches!(
            operation.routing(),
            Some(atlas_core::RoutingPlan::Scored(_) | atlas_core::RoutingPlan::Hashed(_))
        );
        let tensor = if selection_members {
            let mut weights = expected
                .tensors
                .iter()
                .filter(|t| t.role == TensorRole::Weight);
            match (weights.next(), weights.next()) {
                (Some(value), None) => value,
                _ => return Err(invalid(LinearContract::TensorCount)),
            }
        } else {
            if expected.tensors.len() != 1 {
                return Err(invalid(LinearContract::TensorCount));
            }
            let tensor = &expected.tensors[0];
            if tensor.role != TensorRole::Weight {
                return Err(invalid(LinearContract::TensorRole));
            }
            tensor
        };
        if tensor.shape.len() != 2 {
            return Err(invalid(LinearContract::TensorRank));
        }
        let (rows, columns) = (tensor.shape[0], tensor.shape[1]);
        let geometry = match LinearGeometry::new(columns, rows, tensor.stored_dtype) {
            Ok(value) => value,
            Err(source) => {
                return Err(RuntimeError::LinearBackend {
                    operation: operation_index,
                    phase: LinearExecutionOperation::Execute,
                    source,
                });
            }
        };
        if geometry.weight_bytes() != tensor.byte_len {
            return Err(invalid(LinearContract::TensorMetadata));
        }
        let state = match self.weights.residency.state(group) {
            Some(value) => value,
            None => return Err(RuntimeError::UnknownWeightGroup { group }),
        };
        if state.device() != TierState::Resident {
            return Err(RuntimeError::DeviceStateNotReady {
                group,
                device: state.device(),
            });
        }
        match self.weights.device_store.validate_complete_group(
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
        let stored_group = match self.weights.device_store.group(group) {
            Some(value) => value,
            None => {
                return Err(RuntimeError::DeviceStoreResidencyMismatch {
                    group,
                    device: state.device(),
                    store_present: false,
                });
            }
        };
        let stored = match stored_group.tensor(tensor.id) {
            Some(value) => value,
            None => return Err(invalid(LinearContract::TensorMetadata)),
        };
        let device = self.device_memory.device().id();
        if stored.role() != TensorRole::Weight
            || stored.shape() != tensor.shape
            || stored.stored_dtype() != tensor.stored_dtype
            || stored.byte_len() != tensor.byte_len
            || stored.device_id() != device
        {
            return Err(invalid(LinearContract::TensorMetadata));
        }
        let activation = match self.activation_store.activation(input) {
            Some(value) => value,
            None => {
                return Err(RuntimeError::ActivationStore {
                    activation: input,
                    source: ActivationStoreError::UnknownActivation { id: input },
                });
            }
        };
        if activation.logical_dtype() != StoredDType::F32
            || activation.device_id() != device
            || activation.shape().len() != 2
            || activation.shape()[0] != 1
        {
            return Err(invalid(LinearContract::ActivationMetadata));
        }
        if activation.shape()[1] != columns {
            return Err(invalid(LinearContract::InputFeatures));
        }
        if activation.byte_len() != geometry.input_bytes()
            || activation.span().length() != geometry.input_bytes()
        {
            return Err(invalid(LinearContract::ActivationMetadata));
        }
        let owned = match activation
            .allocations()
            .get(activation.span().allocation_index())
        {
            Some(value) => value,
            None => return Err(invalid(LinearContract::ActivationMetadata)),
        };
        if owned.byte_len() != owned.allocation().byte_len() {
            return Err(invalid(LinearContract::ActivationMetadata));
        }
        let input_view = match DeviceAllocationView::new(
            owned.allocation(),
            activation.span().offset(),
            activation.span().length(),
        ) {
            Ok(value) => value,
            Err(source) => {
                return Err(RuntimeError::LinearBackend {
                    operation: operation_index,
                    phase: LinearExecutionOperation::Execute,
                    source,
                });
            }
        };
        if input_view.device_id() != device || !input_view.offset().is_multiple_of(4) {
            return Err(invalid(LinearContract::ActivationMetadata));
        }
        let span = stored.span();
        let weight = match stored_group.allocations().get(span.allocation_index()) {
            Some(value) => value,
            None => return Err(invalid(LinearContract::TensorMetadata)),
        };
        let view =
            match DeviceAllocationView::new(weight.allocation(), span.offset(), span.length()) {
                Ok(value) => value,
                Err(source) => {
                    return Err(RuntimeError::LinearBackend {
                        operation: operation_index,
                        phase: LinearExecutionOperation::Execute,
                        source,
                    });
                }
            };
        if view.device_id() != device
            || view.length() != geometry.weight_bytes()
            || !view
                .offset()
                .is_multiple_of(if tensor.stored_dtype == StoredDType::Bf16 {
                    2
                } else {
                    4
                })
        {
            return Err(invalid(LinearContract::TensorMetadata));
        }
        Ok(CheckedLinear {
            input,
            group,
            tensor: tensor.id,
            columns,
            rows,
            dtype: tensor.stored_dtype,
            output_bytes: geometry.output_bytes(),
        })
    }
}

impl<B: LinearExecutionBackend> Runtime<B> {
    pub fn execute_linear_scheduler_action(
        &mut self,
        action: SchedulerAction,
    ) -> Result<SchedulerActionOutcome, RuntimeError> {
        self.execute_linear_scheduler_action_measured(
            action,
            &mut crate::observability::ExecutionMeasurements::default(),
        )
    }

    pub(super) fn execute_linear_scheduler_action_measured(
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
            } => {
                if matches!(
                    self.plan
                        .operations()
                        .get(operation_index)
                        .map(|o| o.kind()),
                    Some(OperationKind::Routing { .. })
                ) {
                    return Err(RuntimeError::RoutingExecutionBackendRequired {
                        operation: operation_index,
                    });
                }
                let execution = input.execution();
                let started = Instant::now();
                let result =
                    self.execute_linear_operation(operation_index, input, started, measurements);
                match result {
                    Ok(outcome) => Ok(outcome),
                    Err(error) => {
                        tracing::error!(execution_trace_id=execution.execution_trace_id().value(), token_position=execution.token_position().value(), token_id=execution.token_id().value(), operation_index, backend_kind=self.device_memory.device().backend().name(), device_ordinal=self.device_memory.device().ordinal(), elapsed_microseconds=elapsed_microseconds(started), quarantined_bytes=self.activation_store.quarantined_bytes(), result="failed", error=%error, "linear execution failed");
                        Err(error)
                    }
                }
            }
        }
    }

    pub(super) fn execute_staged_linear(
        &mut self,
        operation: usize,
        checked: &CheckedLinear,
        staged: &mut StagedDeviceActivation<B::Allocation>,
        measurements: &mut crate::observability::ExecutionMeasurements,
    ) -> Result<(), RuntimeError> {
        let invalid = |contract| RuntimeError::LinearContract {
            operation,
            contract,
        };
        let activation = match self.activation_store.activation(checked.input) {
            Some(value) => value,
            None => return Err(invalid(LinearContract::ActivationMetadata)),
        };
        let input_span = activation.span();
        let input_allocation = match activation.allocations().get(input_span.allocation_index()) {
            Some(value) => value.allocation(),
            None => return Err(invalid(LinearContract::ActivationMetadata)),
        };
        let group = match self.weights.device_store.group(checked.group) {
            Some(value) => value,
            None => return Err(invalid(LinearContract::TensorMetadata)),
        };
        let tensor = match group.tensor(checked.tensor) {
            Some(value) => value,
            None => return Err(invalid(LinearContract::TensorMetadata)),
        };
        let span = tensor.span();
        let weights = match group.allocations().get(span.allocation_index()) {
            Some(value) => value.allocation(),
            None => return Err(invalid(LinearContract::TensorMetadata)),
        };
        let backend_error = |source| RuntimeError::LinearBackend {
            operation,
            phase: LinearExecutionOperation::Execute,
            source,
        };
        let input = match DeviceAllocationView::new(
            input_allocation,
            input_span.offset(),
            input_span.length(),
        ) {
            Ok(value) => value,
            Err(source) => return Err(backend_error(source)),
        };
        let weights = match DeviceAllocationView::new(weights, span.offset(), span.length()) {
            Ok(value) => value,
            Err(source) => return Err(backend_error(source)),
        };
        let output = match staged.allocation_mut(0) {
            Some(value) => value,
            None => return Err(invalid(LinearContract::ActivationMetadata)),
        };
        let output = match DeviceAllocationViewMut::new(output, 0, checked.output_bytes) {
            Ok(value) => value,
            Err(source) => return Err(backend_error(source)),
        };
        let execution_started = Instant::now();
        let execution_result = self.device_memory.execute_linear_to_f32(
            input,
            weights,
            checked.columns,
            checked.rows,
            checked.dtype,
            output,
        );
        crate::observability::add_time(
            &mut measurements.execution_nanoseconds,
            execution_started.elapsed().as_nanos(),
            &mut measurements.measurement_saturated,
        );
        match execution_result {
            Ok(()) => {}
            Err(source) => return Err(backend_error(source)),
        }
        let synchronization_started = Instant::now();
        let synchronization_result =
            wait_unless_deferred(measurements.defer, || self.device_memory.wait());
        crate::observability::add_time(
            &mut measurements.synchronization_nanoseconds,
            synchronization_started.elapsed().as_nanos(),
            &mut measurements.measurement_saturated,
        );
        match synchronization_result {
            Ok(()) => Ok(()),
            Err(source) => Err(RuntimeError::LinearBackend {
                operation,
                phase: LinearExecutionOperation::Synchronize,
                source,
            }),
        }
    }
}

#[cfg(test)]
mod tests;

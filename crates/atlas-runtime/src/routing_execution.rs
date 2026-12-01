use super::*;
use crate::{
    CleanupStatus, PreparationMeasurements, ResolutionResult, RoutingMeasurements,
    WeightResolution, WeightResolutionOutcome,
};
use atlas_backend::{LinearExecutionBackend, RouterScoreReadbackBackend};
use atlas_core::{
    ExecutionContext, ExpertSelection, RoutingDecision, RoutingPlan, StoredDType, TensorRole,
    WeightGroupId,
};

enum SelectionData {
    None,
    Bias(Vec<f32>),
    Row(Vec<i64>),
}
#[derive(Debug)]
pub enum RouterActionOutcome {
    Prepared(SchedulerActionOutcome),
    Routed(RoutingDecision),
}
fn executable_routing(routing: Option<&RoutingPlan>) -> bool {
    matches!(
        routing,
        Some(RoutingPlan::Dense(_) | RoutingPlan::Scored(_) | RoutingPlan::Hashed(_))
    )
}
fn cleanup_failed(error: &RuntimeError) -> bool {
    matches!(
        error,
        RuntimeError::DeviceCleanup { .. }
            | RuntimeError::DeviceRelease { .. }
            | RuntimeError::ActivationCleanup { .. }
            | RuntimeError::ActivationRelease { .. }
            | RuntimeError::RoutingCleanup { .. }
    )
}
impl<B: LinearExecutionBackend + RouterScoreReadbackBackend> Runtime<B> {
    pub fn execute_router_scheduler_action(
        &mut self,
        action: SchedulerAction,
        measurements: &mut RoutingMeasurements,
    ) -> Result<RouterActionOutcome, RuntimeError> {
        match action {
            SchedulerAction::EnsureHost {
                group,
                operation_index,
                execution,
            } => {
                let started = Instant::now();
                let result = self.ensure_host_group_measured(
                    group,
                    operation_index,
                    execution,
                    &mut measurements.preparation,
                );
                crate::observability::add_time(
                    &mut measurements.preparation.preparation_nanoseconds,
                    started.elapsed().as_nanos(),
                    &mut measurements.preparation.measurement_saturated,
                );
                match result {
                    Ok(v) => Ok(RouterActionOutcome::Prepared(v)),
                    Err(e) => Err(e),
                }
            }
            SchedulerAction::EnsureDevice {
                group,
                operation_index,
                execution,
            } => {
                let started = Instant::now();
                let before = measurements.preparation.synchronization_nanoseconds;
                let result = self.ensure_device_group_measured(
                    group,
                    operation_index,
                    execution,
                    &mut measurements.preparation,
                );
                crate::observability::add_time(
                    &mut measurements.preparation.preparation_nanoseconds,
                    started.elapsed().as_nanos().saturating_sub(
                        measurements.preparation.synchronization_nanoseconds - before,
                    ),
                    &mut measurements.preparation.measurement_saturated,
                );
                match result {
                    Ok(v) => Ok(RouterActionOutcome::Prepared(v)),
                    Err(e) => Err(e),
                }
            }
            SchedulerAction::Execute {
                operation_index,
                input,
            } => match self.compute_routing(operation_index, input, measurements) {
                Ok(v) => Ok(RouterActionOutcome::Routed(v)),
                Err(e) => Err(e),
            },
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
        }
    }
    fn compute_routing(
        &mut self,
        operation: usize,
        input: OperationInput,
        measurements: &mut RoutingMeasurements,
    ) -> Result<RoutingDecision, RuntimeError> {
        if !self.plan.operations().get(operation).is_some_and(|o| {
            matches!(o.kind(), OperationKind::Routing { .. }) && executable_routing(o.routing())
        }) {
            return Err(RuntimeError::RoutingContract { operation });
        }
        let checked = match self.validate_linear(operation, input) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        // Host-side selection data (bias, hash row) is read and validated before
        // any activation is reserved or allocated: a missing or malformed host
        // tensor, or a token outside the table, then fails without device work.
        let selection = match self.read_selection_data(operation, checked.group, input.execution())
        {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let count = match usize::try_from(checked.rows) {
            Ok(v) => v,
            Err(_) => return Err(RuntimeError::RoutingContract { operation }),
        };
        let activation = match self.activation_store.reserve(checked.output_bytes) {
            Ok(v) => v,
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
        let mut scores = Vec::new();
        match scores.try_reserve_exact(count) {
            Ok(()) => {}
            Err(source) => {
                return Err(cancel_activation_reservation(
                    &mut self.activation_store,
                    activation,
                    RuntimeError::RouterHostAllocation { source },
                ));
            }
        }
        scores.resize(count, 0.);
        let allocation = match self
            .device_memory
            .allocate_device_bytes(checked.output_bytes)
        {
            Ok(v) => v,
            Err(source) => {
                return Err(cancel_activation_reservation(
                    &mut self.activation_store,
                    activation,
                    RuntimeError::ActivationAllocation { activation, source },
                ));
            }
        };
        let mut staged = StagedDeviceActivation::new(
            activation,
            StoredDType::F32,
            vec![1, checked.rows],
            checked.output_bytes,
            self.device_memory.device().id(),
            DeviceActivationSpan::new(0, 0, checked.output_bytes),
        );
        staged.push_allocation(allocation, checked.output_bytes);
        let mut numerical = crate::observability::ExecutionMeasurements::default();
        let result = self.execute_staged_linear(operation, &checked, &mut staged, &mut numerical);
        numerical.accumulate(
            &mut measurements.execution_nanoseconds,
            &mut measurements.synchronization_nanoseconds,
            &mut measurements.measurement_saturated,
        );
        match result {
            Ok(()) => {}
            Err(primary) => {
                measurements.score_cleanup_attempted = true;
                return Err(cleanup_staged_activation(
                    &mut self.activation_store,
                    &mut self.device_memory,
                    activation,
                    staged,
                    primary,
                    input.execution(),
                    operation,
                ));
            }
        }
        match self.activation_store.commit(activation, staged) {
            Ok(()) => {}
            Err(failure) => {
                let (source, staged) = failure.into_parts();
                measurements.score_cleanup_attempted = true;
                return Err(cleanup_staged_activation(
                    &mut self.activation_store,
                    &mut self.device_memory,
                    activation,
                    staged,
                    RuntimeError::ActivationStore { activation, source },
                    input.execution(),
                    operation,
                ));
            }
        }
        let result = self.read_router_activation(operation, activation, &mut scores, measurements);
        measurements.score_cleanup_attempted = true;
        let cleanup = self.evict_activation(activation);
        match (result, cleanup) {
            (Ok(()), Ok(_)) => {}
            (Err(primary), Ok(_)) => return Err(primary),
            (Ok(()), Err(e)) => return Err(e),
            (Err(primary), Err(secondary)) => {
                return Err(RuntimeError::RoutingCleanup {
                    primary: Box::new(primary),
                    secondary: Box::new(secondary),
                });
            }
        }
        let metadata = match self
            .plan
            .operations()
            .get(operation)
            .and_then(|o| o.routing())
        {
            Some(v) if executable_routing(Some(v)) => v,
            _ => return Err(RuntimeError::RoutingContract { operation }),
        };
        let decision = match (metadata, &selection) {
            (RoutingPlan::Dense(v), SelectionData::None) => {
                RoutingDecision::from_scores(v, &scores)
            }
            (RoutingPlan::Scored(v), SelectionData::Bias(bias)) => {
                RoutingDecision::from_scored(v, &scores, Some(bias))
            }
            (RoutingPlan::Scored(v), SelectionData::None) => {
                RoutingDecision::from_scored(v, &scores, None)
            }
            (RoutingPlan::Hashed(v), SelectionData::Row(row)) => {
                RoutingDecision::from_hashed(v, input.execution().token_id(), &scores, row)
            }
            _ => return Err(RuntimeError::RoutingContract { operation }),
        };
        match decision {
            Ok(v) => Ok(v),
            Err(source) => Err(RuntimeError::RoutingSelection { operation, source }),
        }
    }
    fn read_selection_data(
        &self,
        operation: usize,
        group: WeightGroupId,
        execution: ExecutionContext,
    ) -> Result<SelectionData, RuntimeError> {
        let routing = match self
            .plan
            .operations()
            .get(operation)
            .and_then(|o| o.routing())
        {
            Some(v) => v,
            None => return Err(RuntimeError::RoutingContract { operation }),
        };
        match routing {
            RoutingPlan::Scored(v) if v.selection_bias() => {
                let bytes = match self.host_selection_bytes(
                    operation,
                    group,
                    TensorRole::RouterSelectionBias,
                    StoredDType::F32,
                ) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                let mut bias = Vec::new();
                match bias.try_reserve_exact(bytes.len() / 4) {
                    Ok(()) => {}
                    Err(source) => return Err(RuntimeError::RouterHostAllocation { source }),
                }
                for c in bytes.chunks_exact(4) {
                    bias.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                }
                Ok(SelectionData::Bias(bias))
            }
            RoutingPlan::Hashed(v) => {
                let row_index = match v.row_index(execution.token_id()) {
                    Ok(v) => v,
                    Err(source) => {
                        return Err(RuntimeError::RoutingSelection { operation, source });
                    }
                };
                let bytes = match self.host_selection_bytes(
                    operation,
                    group,
                    TensorRole::RouterHashTable,
                    StoredDType::I64,
                ) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                let row_bytes = match v.top_k().checked_mul(8) {
                    Some(v) => v,
                    None => return Err(RuntimeError::RoutingContract { operation }),
                };
                let row_ordinal = match usize::try_from(row_index) {
                    Ok(v) => v,
                    Err(_) => return Err(RuntimeError::RoutingContract { operation }),
                };
                let start = match row_ordinal.checked_mul(row_bytes) {
                    Some(v) => v,
                    None => return Err(RuntimeError::RoutingContract { operation }),
                };
                let row = match start
                    .checked_add(row_bytes)
                    .and_then(|end| bytes.get(start..end))
                {
                    Some(v) => v,
                    None => return Err(RuntimeError::RoutingContract { operation }),
                };
                let mut ids = Vec::new();
                match ids.try_reserve_exact(v.top_k()) {
                    Ok(()) => {}
                    Err(source) => return Err(RuntimeError::RouterHostAllocation { source }),
                }
                for c in row.chunks_exact(8) {
                    ids.push(i64::from_le_bytes([
                        c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7],
                    ]));
                }
                // Reject a malformed row now, before any score exists.
                match v.expert_ids(execution.token_id(), &ids) {
                    Ok(_) => Ok(SelectionData::Row(ids)),
                    Err(source) => Err(RuntimeError::RoutingSelection { operation, source }),
                }
            }
            RoutingPlan::Dense(_) | RoutingPlan::Scored(_) => Ok(SelectionData::None),
            RoutingPlan::Unsupported => Err(RuntimeError::RoutingContract { operation }),
        }
    }
    fn host_selection_bytes(
        &self,
        operation: usize,
        group: WeightGroupId,
        role: TensorRole,
        dtype: StoredDType,
    ) -> Result<&[u8], RuntimeError> {
        let expected = match self.expected_groups.get(&group) {
            Some(v) => v,
            None => return Err(RuntimeError::UnknownWeightGroup { group }),
        };
        let tensor = match expected.tensors.iter().find(|t| t.role == role) {
            Some(v) => v,
            None => return Err(RuntimeError::RoutingContract { operation }),
        };
        if tensor.stored_dtype != dtype {
            return Err(RuntimeError::RouterHostTensorDType {
                operation,
                tensor: tensor.id,
                expected: dtype,
                actual: tensor.stored_dtype,
            });
        }
        let host_group = match self.host_store.group(group) {
            Some(v) => v,
            None => {
                let host = match self.residency.state(group) {
                    Some(state) => state.host(),
                    None => return Err(RuntimeError::UnknownWeightGroup { group }),
                };
                return Err(RuntimeError::HostStateNotReady { group, host });
            }
        };
        let buffer = match host_group.tensor(tensor.id) {
            Some(v) => v,
            None => {
                return Err(RuntimeError::MissingHostTensor {
                    group,
                    tensor: tensor.id,
                });
            }
        };
        if buffer.byte_len() != tensor.byte_len {
            return Err(RuntimeError::RouterHostTensorLength {
                operation,
                tensor: tensor.id,
                expected: tensor.byte_len,
                actual: buffer.byte_len(),
            });
        }
        Ok(buffer.bytes())
    }
    fn read_router_activation(
        &mut self,
        operation: usize,
        id: ActivationId,
        output: &mut [f32],
        measurements: &mut RoutingMeasurements,
    ) -> Result<(), RuntimeError> {
        let activation = match self.activation_store.activation(id) {
            Some(v) => v,
            None => return Err(RuntimeError::RoutingContract { operation }),
        };
        let span = activation.span();
        let allocation = match activation.allocations().get(span.allocation_index()) {
            Some(v) => v.allocation(),
            None => return Err(RuntimeError::RoutingContract { operation }),
        };
        let view = match DeviceAllocationView::new(allocation, span.offset(), span.length()) {
            Ok(v) => v,
            Err(source) => return Err(RuntimeError::RouterReadback { operation, source }),
        };
        crate::observability::add(
            &mut measurements.score_readback_bytes_attempted,
            span.length(),
            &mut measurements.measurement_saturated,
        );
        let started = Instant::now();
        let copy = self.device_memory.read_router_scores(view, output);
        crate::observability::add_time(
            &mut measurements.score_readback_nanoseconds,
            started.elapsed().as_nanos(),
            &mut measurements.measurement_saturated,
        );
        match copy {
            Ok(()) => crate::observability::add(
                &mut measurements.score_readback_bytes,
                span.length(),
                &mut measurements.measurement_saturated,
            ),
            Err(source) => return Err(RuntimeError::RouterReadback { operation, source }),
        }
        let started = Instant::now();
        let sync = self.device_memory.synchronize_router_score_readback();
        crate::observability::add_time(
            &mut measurements.synchronization_nanoseconds,
            started.elapsed().as_nanos(),
            &mut measurements.measurement_saturated,
        );
        match sync {
            Ok(()) => Ok(()),
            Err(source) => Err(RuntimeError::RouterReadback { operation, source }),
        }
    }
}
impl<B: DeviceMemoryBackend> Runtime<B> {
    pub fn resolve_selected_weights(
        &mut self,
        operation_index: usize,
        execution: ExecutionContext,
        layer: u32,
        selection: ExpertSelection,
        work: crate::SelectedWeightWork,
    ) -> WeightResolutionOutcome {
        let initial_source = work.initial_source();
        let started = Instant::now();
        let before = self.device_store.quarantined_bytes();
        let mut measurements = PreparationMeasurements::default();
        let group = selection.group();
        let result = self.resolve_selected_group(
            operation_index,
            execution,
            layer,
            selection,
            work,
            &mut measurements,
        );
        measurements.preparation_nanoseconds = started
            .elapsed()
            .as_nanos()
            .saturating_sub(measurements.synchronization_nanoseconds);
        let quarantined_bytes = self.device_store.quarantined_bytes().saturating_sub(before);
        let resolution = match &result {
            Ok(()) => ResolutionResult::Ready,
            Err(
                RuntimeError::InsufficientDeviceCapacity { .. }
                | RuntimeError::InsufficientHostCapacity { .. },
            ) => ResolutionResult::CapacityRefused,
            Err(_) => ResolutionResult::Failed,
        };
        let cleanup = if quarantined_bytes != 0 {
            CleanupStatus::Quarantined
        } else if result.as_ref().err().is_some_and(cleanup_failed) {
            CleanupStatus::Failed
        } else if result.is_err() && measurements.h2d_bytes_attempted != 0 {
            CleanupStatus::Released
        } else {
            CleanupStatus::NotNeeded
        };
        let observation = WeightResolution {
            execution,
            operation_index,
            layer,
            selection,
            initial_source,
            movement: initial_source.movement(),
            measurements,
            host_bytes_retained: match self.host_store.group(group) {
                Some(v) => v.byte_len(),
                None => 0,
            },
            device_ready: result.is_ok()
                && self
                    .residency
                    .state(group)
                    .is_some_and(|s| s.device() == TierState::Resident),
            device: self.device_memory.device().id(),
            result: resolution,
            cleanup,
            quarantined_bytes,
        };
        WeightResolutionOutcome {
            observation,
            result,
        }
    }
    fn resolve_selected_group(
        &mut self,
        operation: usize,
        execution: ExecutionContext,
        layer: u32,
        selection: ExpertSelection,
        work: crate::SelectedWeightWork,
        measurements: &mut PreparationMeasurements,
    ) -> Result<(), RuntimeError> {
        let op = match self.plan.operations().get(operation) {
            Some(v) if v.kind() == &OperationKind::SparseExperts { layer } => v,
            _ => return Err(RuntimeError::RoutingContract { operation }),
        };
        if !op
            .routed_weight_groups()
            .is_some_and(|r| r.candidates().any(|id| id == selection.group()))
        {
            return Err(RuntimeError::RoutingContract { operation });
        }
        let group = selection.group();
        let state = match self.residency.state(group) {
            Some(v) => v,
            None => return Err(RuntimeError::UnknownWeightGroup { group }),
        };
        let snapshot_matches = matches!(
            (work, state.host(), state.device()),
            (
                crate::SelectedWeightWork::ValidateDeviceResident,
                _,
                TierState::Resident
            ) | (
                crate::SelectedWeightWork::TransferHostToDevice,
                TierState::Resident,
                TierState::Absent
            ) | (
                crate::SelectedWeightWork::LoadAndTransfer,
                TierState::Absent,
                TierState::Absent
            )
        );
        if !snapshot_matches {
            return Err(RuntimeError::SelectedPreparationStateChanged {
                group,
                expected: work,
            });
        }
        if work == crate::SelectedWeightWork::LoadAndTransfer {
            match self.ensure_host_group_measured(group, operation, execution, measurements) {
                Ok(_) => {}
                Err(e) => return Err(e),
            }
        }
        match self.ensure_device_group_measured(group, operation, execution, measurements) {
            Ok(_) => Ok(()),
            Err(e) => Err(e),
        }
    }
}

#[derive(Clone, Copy)]
enum RouterProgress {
    Pending,
    Computed,
}

impl crate::TokenExecution {
    pub fn route_and_prepare<B: LinearExecutionBackend + RouterScoreReadbackBackend>(
        &mut self,
        runtime: &mut Runtime<B>,
        router_operation: usize,
        routed_operation: usize,
        input: ActivationId,
    ) -> Result<RoutingDecision, RuntimeError> {
        let started = Instant::now();
        let before_activation = runtime.activation_store.quarantined_bytes();
        let before_weights = runtime.device_store.quarantined_bytes();
        let mut measurements = RoutingMeasurements::default();
        let mut progress = RouterProgress::Pending;
        let result = self.route_prefix(
            runtime,
            router_operation,
            routed_operation,
            input,
            &mut measurements,
            &mut progress,
        );
        self.record_router(measurements);
        self.quarantine(
            runtime
                .activation_store
                .quarantined_bytes()
                .saturating_sub(before_activation),
        );
        self.quarantine(
            runtime
                .device_store
                .quarantined_bytes()
                .saturating_sub(before_weights),
        );
        if measurements.score_cleanup_attempted {
            self.cleanup(CleanupStatus::Released);
        }
        if result.as_ref().err().is_some_and(cleanup_failed) {
            self.cleanup(CleanupStatus::Failed);
        }
        let execution = self.summary.execution;
        if matches!(progress, RouterProgress::Pending) {
            tracing::info!(
                execution_trace_id = execution.execution_trace_id().value(),
                token_id = execution.token_id().value(),
                token_position = execution.token_position().value(),
                operation_index = router_operation,
                routed_operation_index = routed_operation,
                selected_expert_count = 0_u64,
                result = "failed",
                "routing operation summary"
            );
        }
        if result.is_err() {
            self.summary.failed = true;
        }
        tracing::info!(
            execution_trace_id = execution.execution_trace_id().value(),
            token_id = execution.token_id().value(),
            token_position = execution.token_position().value(),
            operation_index = router_operation,
            routed_operation_index = routed_operation,
            backend_kind = runtime.device_memory.device().backend().name(),
            device_ordinal = runtime.device_memory.device().ordinal(),
            elapsed_microseconds = elapsed_microseconds(started),
            result = if result.is_ok() {
                "completed"
            } else {
                "failed"
            },
            scope = "routing_and_preparation",
            expert_execution = false,
            "routing prefix finished"
        );
        result
    }
    fn route_prefix<B: LinearExecutionBackend + RouterScoreReadbackBackend>(
        &mut self,
        runtime: &mut Runtime<B>,
        router_operation: usize,
        routed_operation: usize,
        input: ActivationId,
        measurements: &mut RoutingMeasurements,
        progress: &mut RouterProgress,
    ) -> Result<RoutingDecision, RuntimeError> {
        let layer = match runtime.plan.operations().get(router_operation) {
            Some(op) if executable_routing(op.routing()) => match op.kind() {
                OperationKind::Routing { layer } => *layer,
                _ => {
                    return Err(RuntimeError::RoutingContract {
                        operation: router_operation,
                    });
                }
            },
            _ => {
                return Err(RuntimeError::RoutingContract {
                    operation: router_operation,
                });
            }
        };
        match runtime.plan.operations().get(routed_operation) {
            Some(op) if op.kind() == &OperationKind::SparseExperts { layer } => {}
            _ => {
                return Err(RuntimeError::RoutingContract {
                    operation: routed_operation,
                });
            }
        }
        let execution = self.summary.execution;
        let operation_input = OperationInput::Activation {
            execution,
            activation: input,
        };
        let actions = match runtime.next_actions(router_operation, Some(operation_input), None) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let mut routed = None;
        for action in actions {
            match runtime.execute_router_scheduler_action(action, measurements) {
                Ok(RouterActionOutcome::Prepared(_)) => {}
                Ok(RouterActionOutcome::Routed(decision)) => routed = Some(decision),
                Err(e) => return Err(e),
            }
        }
        let decision = match routed {
            Some(v) => v,
            None => {
                return Err(RuntimeError::RoutingContract {
                    operation: router_operation,
                });
            }
        };
        tracing::info!(
            execution_trace_id = execution.execution_trace_id().value(),
            token_id = execution.token_id().value(),
            token_position = execution.token_position().value(),
            operation_index = router_operation,
            routed_operation_index = routed_operation,
            layer,
            selected_expert_count = decision.selections().len(),
            score_readback_bytes = measurements.score_readback_bytes,
            result = "computed",
            "routing operation summary"
        );
        *progress = RouterProgress::Computed;
        let actions =
            match runtime.next_actions(routed_operation, Some(operation_input), Some(&decision)) {
                Ok(v) => v,
                Err(e) => return Err(e),
            };
        // Count selections from the one pre-action snapshot, including groups that
        // will be explicitly marked unattempted after an earlier failure.
        for action in &actions {
            if let SchedulerAction::PrepareSelectedGroup {
                selection,
                initial_source,
                ..
            } = action
            {
                self.selected(*initial_source);
                tracing::info!(
                    execution_trace_id = execution.execution_trace_id().value(),
                    token_id = execution.token_id().value(),
                    token_position = execution.token_position().value(),
                    operation_index = routed_operation,
                    routing_operation_index = router_operation,
                    layer,
                    group_id = selection.group().value(),
                    selection_rank = selection.rank(),
                    raw_router_score = f64::from(selection.raw_score()),
                    normalized_routing_weight = selection.normalized_weight().map(f64::from),
                    "expert selected"
                );
            }
        }
        let mut primary = None;
        for action in actions {
            match action {
                SchedulerAction::PrepareSelectedGroup {
                    operation_index,
                    execution,
                    layer,
                    selection,
                    initial_source,
                    work,
                } => {
                    if primary.is_some() {
                        let observation = WeightResolution {
                            execution,
                            operation_index,
                            layer,
                            selection,
                            initial_source,
                            movement: initial_source.movement(),
                            measurements: PreparationMeasurements::default(),
                            host_bytes_retained: match runtime.host_store.group(selection.group()) {
                                Some(v) => v.byte_len(),
                                None => 0,
                            },
                            device_ready: false,
                            device: runtime.device_memory.device().id(),
                            result: ResolutionResult::NotAttempted,
                            cleanup: CleanupStatus::NotNeeded,
                            quarantined_bytes: 0,
                        };
                        crate::observability::emit_resolution(router_operation, &observation);
                        continue;
                    }
                    let outcome = runtime.resolve_selected_weights(
                        operation_index,
                        execution,
                        layer,
                        selection,
                        work,
                    );
                    self.record_preparation(outcome.observation.measurements);
                    self.cleanup(outcome.observation.cleanup);
                    crate::observability::emit_resolution(router_operation, &outcome.observation);
                    match outcome.result {
                        Ok(()) => {}
                        Err(e) => primary = Some(e),
                    }
                }
                SchedulerAction::ExecuteRouted { .. } => {} // No expert MLP runs in Milestone 3.
                other => {
                    if primary.is_none() {
                        match runtime.execute_router_scheduler_action(other, measurements) {
                            Ok(_) => {}
                            Err(e) => primary = Some(e),
                        }
                    }
                }
            }
        }
        match primary {
            Some(e) => Err(e),
            None => Ok(decision),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::*;
    use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
    use atlas_core::*;
    use {atlas_backend::*, atlas_backend_cpu::*};
    mod fixtures {
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/support/routing.rs"
        ));
    }
    use fixtures::*;
    #[test]
    fn score_commit_failure_never_publishes_a_decision_or_leaves_a_score_activation() {
        let (_d, mut r, input) = fixture(68, ReferenceFaultPlan::new());
        r.activation_store.fail_next_commit_for_test();
        let mut token = TokenExecution::new(context(1));
        assert!(matches!(
            token.route_and_prepare(&mut r, 1, 2, input),
            Err(RuntimeError::ActivationStore {
                source: ActivationStoreError::AccountingOverflow,
                ..
            })
        ));
        let summary = token.finish();
        assert_eq!(summary.selected_expert_count, 0);
        assert_eq!(summary.cleanup, CleanupStatus::Released);
        input_preserved(&r, input);
    }
    #[test]
    fn primary_readback_and_secondary_release_errors_survive_permanent_quarantine() {
        let (_d, mut r, input) = fixture(
            68,
            ReferenceFaultPlan::new()
                .fail_router_readback_on_call(1)
                .fail_release_on_call(1),
        );
        warm(&mut r, 2, true);
        let mut token = TokenExecution::new(context(1));
        assert!(
            matches!(token.route_and_prepare(&mut r,1,2,input),Err(RuntimeError::RoutingCleanup{primary,secondary})if matches!(*primary,RuntimeError::RouterReadback{source:BackendError::ReferenceRouterReadbackFault{..},..})&&matches!(*secondary,RuntimeError::ActivationRelease{source:BackendError::ReferenceMemoryFault{operation:DeviceMemoryOperation::Release,..},..}))
        );
        let summary = token.finish();
        assert_eq!(summary.quarantined_bytes, 12);
        assert_eq!(summary.cleanup, CleanupStatus::Quarantined);
        assert_eq!(r.activation_store.quarantined_bytes(), 12);
        input_preserved(&r, input);
        let before = ok(r.device_memory.probe().timeline()).len();
        let mut next = TokenExecution::new(context(2));
        assert!(matches!(
            next.route_and_prepare(&mut r, 1, 2, input),
            Err(RuntimeError::InsufficientActivationCapacity {
                required: 12,
                available: 0
            })
        ));
        assert!(next.finish().failed);
        assert_eq!(ok(r.device_memory.probe().timeline()).len(), before);
    }

    mod scored_fixtures {
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/support/scored_routing.rs"
        ));
    }
    use scored_fixtures::*;

    const CAPACITY: u64 = 160;

    fn timeline_len(s: &Scored) -> usize {
        ok(s.runtime.device_memory.probe().timeline()).len()
    }
    fn nothing_retained_but_the_input(s: &Scored) {
        assert_eq!(s.runtime.activation_store.resident_bytes(), 8);
        assert_eq!(s.runtime.activation_store.reserved_bytes(), 0);
        assert_eq!(s.runtime.activation_store.quarantined_bytes(), 0);
    }
    fn selection_facts(s: &Scored, role: TensorRole) -> (TensorId, StoredDType, u64) {
        match s
            .runtime
            .expected_groups
            .get(&s.router_group)
            .and_then(|g| g.tensors.iter().find(|t| t.role == role))
        {
            Some(t) => (t.id, t.stored_dtype, t.byte_len),
            None => panic!("no selection tensor"),
        }
    }
    fn tamper(s: &mut Scored, role: TensorRole, dtype: Option<StoredDType>, len: Option<u64>) {
        let group = s.router_group;
        match s.runtime.expected_groups.get_mut(&group) {
            Some(g) => {
                for t in g.tensors.iter_mut().filter(|t| t.role == role) {
                    if let Some(dtype) = dtype {
                        t.stored_dtype = dtype;
                    }
                    if let Some(len) = len {
                        t.byte_len = len;
                    }
                }
            }
            None => panic!("no router group"),
        }
    }
    fn execute_action(s: &Scored, token: u64) -> SchedulerAction {
        SchedulerAction::Execute {
            operation_index: 1,
            input: OperationInput::Activation {
                execution: token_context(token),
                activation: s.input,
            },
        }
    }
    fn route(s: &mut Scored, token: u64) -> Result<RoutingDecision, RuntimeError> {
        TokenExecution::new(token_context(token)).route_and_prepare(&mut s.runtime, 1, 2, s.input)
    }
    fn picked(d: &RoutingDecision) -> Vec<(u64, usize, u32, u32, u32)> {
        d.selections()
            .map(|e| {
                (
                    e.group().value(),
                    e.rank(),
                    e.raw_score().to_bits(),
                    e.selection_key().to_bits(),
                    e.normalized_weight().map_or(0, f32::to_bits),
                )
            })
            .collect()
    }

    #[test]
    fn scored_router_ranks_by_the_biased_key_and_weights_the_unbiased_scores() {
        let mut s = scored_fixture(
            Variant::ScoredWithBias,
            CAPACITY,
            ReferenceFaultPlan::new(),
            true,
        );
        let mut token = TokenExecution::new(token_context(0));
        let decision = ok(token.route_and_prepare(&mut s.runtime, 1, 2, s.input));
        let (a, c) = (softplus_sqrt(2.), softplus_sqrt(5.));
        let total = a + c;
        assert_eq!(
            picked(&decision),
            vec![
                (
                    2,
                    0,
                    a.to_bits(),
                    (a + 3.).to_bits(),
                    ((a / total) * SCALE).to_bits()
                ),
                (
                    4,
                    1,
                    c.to_bits(),
                    c.to_bits(),
                    ((c / total) * SCALE).to_bits()
                ),
            ]
        );
        assert_eq!(token.finish().selected_expert_count, 2);
        nothing_retained_but_the_input(&s);
    }

    #[test]
    fn hashed_router_follows_the_table_row_of_the_execution_token() {
        let mut s = scored_fixture(Variant::Hashed, CAPACITY, ReferenceFaultPlan::new(), true);
        let (a, b, c) = (softplus_sqrt(2.), softplus_sqrt(1.), softplus_sqrt(5.));
        let d0 = ok(route(&mut s, 0));
        let total = a + c;
        assert_eq!(
            picked(&d0),
            vec![
                (
                    2,
                    0,
                    a.to_bits(),
                    a.to_bits(),
                    ((a / total) * SCALE).to_bits()
                ),
                (
                    4,
                    1,
                    c.to_bits(),
                    c.to_bits(),
                    ((c / total) * SCALE).to_bits()
                ),
            ]
        );
        assert!(a < c);
        let d1 = ok(route(&mut s, 1));
        let total = b + c;
        assert_eq!(
            picked(&d1),
            vec![
                (
                    3,
                    0,
                    b.to_bits(),
                    b.to_bits(),
                    ((b / total) * SCALE).to_bits()
                ),
                (
                    4,
                    1,
                    c.to_bits(),
                    c.to_bits(),
                    ((c / total) * SCALE).to_bits()
                ),
            ]
        );
        nothing_retained_but_the_input(&s);
    }

    #[test]
    fn bad_hash_tokens_and_rows_fail_before_any_device_work() {
        for (token, expected) in [
            (
                4,
                RoutingError::TokenOutOfVocabulary {
                    token: 4,
                    vocabulary: VOCABULARY,
                },
            ),
            (
                u64::MAX,
                RoutingError::TokenOutOfVocabulary {
                    token: u64::MAX,
                    vocabulary: VOCABULARY,
                },
            ),
            (2, RoutingError::HashedDuplicateExpert { candidate: 1 }),
            (3, RoutingError::HashedNegativeExpert { slot: 1, value: -4 }),
        ] {
            let mut s = scored_fixture(Variant::Hashed, CAPACITY, ReferenceFaultPlan::new(), true);
            let before = timeline_len(&s);
            let mut execution = TokenExecution::new(token_context(token));
            let result = execution.route_and_prepare(&mut s.runtime, 1, 2, s.input);
            assert!(
                matches!(&result, Err(RuntimeError::RoutingSelection { operation: 1, source }) if *source == expected),
                "token {token}: {result:?}"
            );
            let summary = execution.finish();
            assert!(summary.failed);
            assert_eq!(summary.selected_expert_count, 0);
            assert_eq!(
                summary.cleanup,
                CleanupStatus::NotNeeded,
                "no score activation may exist"
            );
            assert_eq!(timeline_len(&s), before, "token {token}");
            nothing_retained_but_the_input(&s);
        }
    }

    #[test]
    fn missing_or_malformed_host_selection_data_is_a_typed_error_before_device_work() {
        for variant in [Variant::ScoredWithBias, Variant::Hashed] {
            let mut s = scored_fixture(variant, CAPACITY, ReferenceFaultPlan::new(), true);
            ok(s.runtime.evict_host_group(s.router_group));
            let before = timeline_len(&s);
            let result = s.runtime.execute_router_scheduler_action(
                execute_action(&s, 0),
                &mut RoutingMeasurements::default(),
            );
            assert!(
                matches!(&result, Err(RuntimeError::HostStateNotReady { group, host: TierState::Absent }) if *group == s.router_group),
                "{variant:?}: {result:?}"
            );
            assert_eq!(timeline_len(&s), before);
            nothing_retained_but_the_input(&s);

            let mut s = scored_fixture(variant, CAPACITY, ReferenceFaultPlan::new(), true);
            let role = if variant == Variant::Hashed {
                TensorRole::RouterHashTable
            } else {
                TensorRole::RouterSelectionBias
            };
            let (id, dtype, bytes_len) = selection_facts(&s, role);
            tamper(&mut s, role, Some(StoredDType::U8), None);
            let before = timeline_len(&s);
            let result = s.runtime.execute_router_scheduler_action(
                execute_action(&s, 0),
                &mut RoutingMeasurements::default(),
            );
            assert!(
                matches!(&result, Err(RuntimeError::RouterHostTensorDType { operation: 1, tensor, expected, actual: StoredDType::U8 }) if *tensor == id && *expected == dtype),
                "{variant:?}: {result:?}"
            );
            assert_eq!(timeline_len(&s), before);
            tamper(&mut s, role, Some(dtype), Some(bytes_len + 4));
            let result = s.runtime.execute_router_scheduler_action(
                execute_action(&s, 0),
                &mut RoutingMeasurements::default(),
            );
            assert!(
                matches!(&result, Err(RuntimeError::RouterHostTensorLength { operation: 1, tensor, expected, actual }) if *tensor == id && *expected == bytes_len + 4 && *actual == bytes_len),
                "{variant:?}: {result:?}"
            );
            assert_eq!(timeline_len(&s), before);
            nothing_retained_but_the_input(&s);
        }
    }

    #[test]
    fn a_scored_router_without_bias_needs_no_host_copy() {
        let mut s = scored_fixture(
            Variant::ScoredWithoutBias,
            CAPACITY,
            ReferenceFaultPlan::new(),
            true,
        );
        ok(s.runtime.evict_host_group(s.router_group));
        let decision = ok(s.runtime.execute_router_scheduler_action(
            execute_action(&s, 0),
            &mut RoutingMeasurements::default(),
        ));
        match decision {
            RouterActionOutcome::Routed(d) => {
                assert_eq!(
                    d.selected_groups()
                        .map(WeightGroupId::value)
                        .collect::<Vec<_>>(),
                    vec![4, 2]
                );
            }
            other => panic!("{other:?}"),
        }
        nothing_retained_but_the_input(&s);
    }

    #[test]
    fn scored_and_hashed_score_lifecycle_survives_commit_readback_and_release_faults() {
        for variant in [Variant::ScoredWithBias, Variant::Hashed] {
            let mut s = scored_fixture(variant, CAPACITY, ReferenceFaultPlan::new(), true);
            s.runtime.activation_store.fail_next_commit_for_test();
            let mut token = TokenExecution::new(token_context(1));
            assert!(matches!(
                token.route_and_prepare(&mut s.runtime, 1, 2, s.input),
                Err(RuntimeError::ActivationStore {
                    source: ActivationStoreError::AccountingOverflow,
                    ..
                })
            ));
            let summary = token.finish();
            assert_eq!(summary.selected_expert_count, 0);
            assert_eq!(summary.cleanup, CleanupStatus::Released);
            nothing_retained_but_the_input(&s);

            let mut s = scored_fixture(
                variant,
                CAPACITY,
                ReferenceFaultPlan::new()
                    .fail_router_readback_on_call(1)
                    .fail_release_on_call(1),
                true,
            );
            let mut token = TokenExecution::new(token_context(1));
            let result = token.route_and_prepare(&mut s.runtime, 1, 2, s.input);
            assert!(
                matches!(&result, Err(RuntimeError::RoutingCleanup { primary, secondary })
                    if matches!(**primary, RuntimeError::RouterReadback { source: BackendError::ReferenceRouterReadbackFault { .. }, .. })
                        && matches!(**secondary, RuntimeError::ActivationRelease { source: BackendError::ReferenceMemoryFault { operation: DeviceMemoryOperation::Release, .. }, .. })),
                "{variant:?}: {result:?}"
            );
            let summary = token.finish();
            assert_eq!(summary.quarantined_bytes, 12);
            assert_eq!(summary.cleanup, CleanupStatus::Quarantined);
            assert_eq!(s.runtime.activation_store.quarantined_bytes(), 12);
            let before = timeline_len(&s);
            let mut next = TokenExecution::new(token_context(1));
            assert!(matches!(
                next.route_and_prepare(&mut s.runtime, 1, 2, s.input),
                Err(RuntimeError::InsufficientActivationCapacity {
                    required: 12,
                    available: 0
                })
            ));
            assert!(next.finish().failed);
            assert_eq!(timeline_len(&s), before);
        }
    }
}

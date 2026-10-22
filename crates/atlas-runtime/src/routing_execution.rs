use super::*;
use crate::{
    CleanupStatus, PreparationMeasurements, ResolutionResult, RoutingMeasurements,
    WeightResolution, WeightResolutionOutcome,
};
use atlas_backends::{LinearExecutionBackend, RouterScoreReadbackBackend};
use atlas_core::{ExecutionContext, ExpertSelection, RoutingDecision, RoutingPlan};

#[derive(Debug)]
pub enum RouterActionOutcome {
    Prepared(SchedulerActionOutcome),
    Routed(RoutingDecision),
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
            matches!(o.kind(), OperationKind::Routing { .. })
                && matches!(o.routing(), Some(RoutingPlan::Dense(_)))
        }) {
            return Err(RuntimeError::RoutingContract { operation });
        }
        let checked = match self.validate_linear(operation, input) {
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
            Some(RoutingPlan::Dense(v)) => v,
            _ => return Err(RuntimeError::RoutingContract { operation }),
        };
        match RoutingDecision::from_scores(metadata, &scores) {
            Ok(v) => Ok(v),
            Err(source) => Err(RuntimeError::RoutingSelection { operation, source }),
        }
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
            atlas_utils::info!(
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
        atlas_utils::info!(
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
            Some(op) if matches!(op.routing(), Some(RoutingPlan::Dense(_))) => match op.kind() {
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
        atlas_utils::info!(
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
                atlas_utils::info!(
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
    use atlas_backends::*;
    use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
    use atlas_core::*;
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
}

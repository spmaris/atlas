use super::*;

#[derive(Clone, Copy)]
enum RouterProgress {
    Pending,
    Computed,
}

/// How much of a routed operation's prefix one call runs.
#[derive(Clone, Debug)]
pub(crate) enum RoutingStage {
    /// Router, selection and weight resolution.
    Whole,
    /// The router and its selection only.
    Decide,
    /// Weight resolution for a selection decided earlier.
    Resolve(RoutingDecision),
}

impl crate::TokenExecution {
    pub fn route_and_prepare<B: LinearExecutionBackend + RouterScoreReadbackBackend>(
        &mut self,
        runtime: &mut Runtime<B>,
        router_operation: usize,
        routed_operation: usize,
        input: ActivationId,
    ) -> Result<RoutingDecision, RuntimeError> {
        self.route_stage(
            runtime,
            (router_operation, routed_operation),
            input,
            RoutingStage::Whole,
        )
    }

    pub(crate) fn route_stage<B: LinearExecutionBackend + RouterScoreReadbackBackend>(
        &mut self,
        runtime: &mut Runtime<B>,
        (router_operation, routed_operation): (usize, usize),
        input: ActivationId,
        stage: RoutingStage,
    ) -> Result<RoutingDecision, RuntimeError> {
        let started = Instant::now();
        let before_activation = runtime.activation_store.quarantined_bytes();
        let before_weights = runtime.weights.device_store.quarantined_bytes();
        let mut measurements = RoutingMeasurements::default();
        let mut progress = RouterProgress::Pending;
        let result = self.route_prefix(
            runtime,
            router_operation,
            routed_operation,
            input,
            (&mut measurements, &mut progress),
            stage,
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
                .weights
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
        (measurements, progress): (&mut RoutingMeasurements, &mut RouterProgress),
        stage: RoutingStage,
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
        let decide_only = matches!(stage, RoutingStage::Decide);
        let decision = match stage {
            RoutingStage::Resolve(decision) => decision,
            RoutingStage::Whole | RoutingStage::Decide => {
                match self.decide(runtime, router_operation, operation_input, measurements) {
                    Ok(decision) => decision,
                    Err(e) => return Err(e),
                }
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
        if decide_only {
            return Ok(decision);
        }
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
        // Every selected group of this decision (and the operation's required
        // groups) must stay resident until the experts have run, so none of
        // them may be evicted to make room for another.
        let protected = actions
            .iter()
            .filter_map(|action| match action {
                SchedulerAction::PrepareSelectedGroup { selection, .. } => Some(selection.group()),
                _ => None,
            })
            .chain(
                runtime
                    .plan
                    .operations()
                    .get(routed_operation)
                    .into_iter()
                    .flat_map(|op| op.required_weight_groups()),
            )
            .collect::<Vec<_>>();
        runtime.weights.protect_weight_groups(protected);
        let load_groups = actions
            .iter()
            .filter_map(|action| match action {
                SchedulerAction::PrepareSelectedGroup {
                    selection,
                    work: crate::SelectedWeightWork::LoadAndTransfer,
                    ..
                } => Some(selection.group()),
                _ => None,
            })
            .collect::<Vec<_>>();
        runtime.prefetch_group_payloads(&load_groups);
        let actions = resolution_order(actions);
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
                            host_bytes_retained: match runtime
                                .weights
                                .host_store
                                .group(selection.group())
                            {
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
                SchedulerAction::ExecuteRouted { .. } => {}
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
        runtime.payloads.finish_prefetch();
        runtime.weights.clear_weight_protection();
        match primary {
            Some(e) => Err(e),
            None => Ok(decision),
        }
    }
}

impl crate::TokenExecution {
    fn decide<B: LinearExecutionBackend + RouterScoreReadbackBackend>(
        &mut self,
        runtime: &mut Runtime<B>,
        router_operation: usize,
        operation_input: OperationInput,
        measurements: &mut RoutingMeasurements,
    ) -> Result<RoutingDecision, RuntimeError> {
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
        match routed {
            Some(v) => Ok(v),
            None => Err(RuntimeError::RoutingContract {
                operation: router_operation,
            }),
        }
    }
}

/// Moves the `PrepareSelectedGroup` actions into resolution order within the
/// slots they occupy: groups that need no storage load first (their uploads
/// overlap the read-ahead), then `LoadAndTransfer` groups, each in the
/// original rank order. Every other action keeps its position.
fn resolution_order(actions: Vec<SchedulerAction>) -> Vec<SchedulerAction> {
    let is_prepare =
        |action: &SchedulerAction| matches!(action, SchedulerAction::PrepareSelectedGroup { .. });
    let layout: Vec<bool> = actions.iter().map(is_prepare).collect();
    let mut prepares = Vec::new();
    let mut others = Vec::new();
    for action in actions {
        if is_prepare(&action) {
            prepares.push(action);
        } else {
            others.push(action);
        }
    }
    // Stable: `false` (no storage load) sorts first.
    prepares.sort_by_key(|action| {
        matches!(
            action,
            SchedulerAction::PrepareSelectedGroup {
                work: crate::SelectedWeightWork::LoadAndTransfer,
                ..
            }
        )
    });
    let mut prepares = prepares.into_iter();
    let mut others = others.into_iter();
    let mut ordered = Vec::with_capacity(layout.len());
    for prepare in layout {
        let next = if prepare {
            prepares.next()
        } else {
            others.next()
        };
        if let Some(action) = next {
            ordered.push(action);
        }
    }
    ordered
}

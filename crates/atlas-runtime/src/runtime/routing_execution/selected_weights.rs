use super::token_routing::RoutingScope;
use super::*;
use crate::SchedulerAction;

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
        let before = self.weights.device_store.quarantined_bytes();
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
        // The read-ahead wait belongs to the group loaded from storage that
        // blocked for it; each group takes what accumulated since the last.
        let prefetch_nanoseconds = if work == crate::SelectedWeightWork::LoadAndTransfer {
            self.payloads.prefetch.take_nanoseconds()
        } else {
            0
        };
        // The group's reads are awaited inside the resolution above, so the
        // elapsed time already covers the blocked part of the read-ahead; adding
        // `prefetch_nanoseconds` here would count it twice.
        measurements.preparation_nanoseconds = started
            .elapsed()
            .as_nanos()
            .saturating_sub(measurements.synchronization_nanoseconds);
        crate::observability::add_time(
            &mut measurements.payload_wait_nanoseconds,
            prefetch_nanoseconds,
            &mut measurements.measurement_saturated,
        );
        let quarantined_bytes = self
            .weights
            .device_store
            .quarantined_bytes()
            .saturating_sub(before);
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
            host_bytes_retained: match self.weights.host_store.group(group) {
                Some(v) => v.byte_len(),
                None => 0,
            },
            device_ready: result.is_ok()
                && self
                    .weights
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
        let state = match self.weights.residency.state(group) {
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
            match self.ensure_weight_group(Tier::Host, group, operation, execution, measurements) {
                Ok(_) => {}
                Err(e) => return Err(e),
            }
        }
        match self.ensure_weight_group(Tier::Device, group, operation, execution, measurements) {
            Ok(_) => Ok(()),
            Err(e) => Err(e),
        }
    }
}

impl crate::TokenExecution {
    /// Resolves every action of a decision in order and ends the preparation.
    pub(in crate::runtime) fn resolve_all<
        B: LinearExecutionBackend + RouterScoreReadbackBackend,
    >(
        &mut self,
        runtime: &mut Runtime<B>,
        router_operation: usize,
        actions: Vec<SchedulerAction>,
        scope: &mut RoutingScope,
    ) -> Result<(), RuntimeError> {
        let mut primary = None;
        for action in actions {
            match self.resolve_action(runtime, router_operation, action, primary.is_none(), scope) {
                Ok(()) => {}
                Err(e) => primary = Some(e),
            }
        }
        runtime.payloads.finish_prefetch();
        runtime.weights.clear_weight_protection();
        match primary {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    /// One action of a resolution. With `attempt` false an earlier one failed:
    /// a selected group is only observed as not attempted.
    pub(in crate::runtime) fn resolve_action<
        B: LinearExecutionBackend + RouterScoreReadbackBackend,
    >(
        &mut self,
        runtime: &mut Runtime<B>,
        router_operation: usize,
        action: SchedulerAction,
        attempt: bool,
        scope: &mut RoutingScope,
    ) -> Result<(), RuntimeError> {
        match action {
            SchedulerAction::PrepareSelectedGroup {
                operation_index,
                execution,
                layer,
                selection,
                initial_source,
                work,
            } => {
                if !attempt {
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
                    return Ok(());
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
                outcome.result
            }
            SchedulerAction::ExecuteRouted { .. } => Ok(()),
            other => {
                if !attempt {
                    return Ok(());
                }
                match runtime.execute_router_scheduler_action(other, &mut scope.measurements) {
                    Ok(_) => Ok(()),
                    Err(e) => Err(e),
                }
            }
        }
    }
}

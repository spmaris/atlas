//! The experts whose weights are already on the device are launched before the
//! missing ones are copied, so the device computes while they are. Every
//! contribution is kept until all are launched and then added in the order
//! `build_experts` adds them, so no bit of the result changes.
//!
//! Under `DecayedFrequency` the decision records each use, so victims, reads
//! and uploads are those of resolving every selection first. Under
//! `LeastRecentlyUsed` the order in which one decision touches its groups
//! changes, and with it later victims, never a result.

mod kept;
use kept::EarlyStage;

use super::*;
use crate::SelectedWeightWork;
use crate::runtime::routing_execution::{RoutingScope, RoutingStage};

/// Bytes of activation store a step needs before it may keep its
/// contributions: one row per selection and the shared one, and a generous
/// bound for the working slots and the final output. Kept rows are live, so no
/// barrier frees them. `None` on overflow.
pub(in crate::runtime) fn early_launch_bytes(
    selected: u64,
    hidden: u64,
    intermediate: u64,
) -> Option<u64> {
    let kept = selected.checked_add(1)?.checked_mul(hidden)?;
    let working = hidden
        .checked_mul(5)?
        .checked_add(intermediate.checked_mul(4)?)?
        .checked_add(hidden.max(intermediate).checked_mul(2)?)?;
    kept.checked_add(working)?.checked_mul(4)
}

fn is_prepare(action: &SchedulerAction) -> bool {
    matches!(action, SchedulerAction::PrepareSelectedGroup { .. })
}

fn is_resident(action: &SchedulerAction) -> bool {
    matches!(
        action,
        SchedulerAction::PrepareSelectedGroup {
            work: SelectedWeightWork::ValidateDeviceResident,
            ..
        }
    )
}

/// The routing side of one step while it resolves.
struct Resolution {
    scope: RoutingScope,
    router: usize,
    /// The first error, whether of a resolution or of a launch. After it
    /// nothing is launched and no further group is resolved.
    failure: Option<RuntimeError>,
    /// Selected groups that are not resolved yet.
    unresolved: usize,
    /// The error was that of a resolution.
    resolution_failed: bool,
}

impl<B: DeviceMemoryBackend> Runtime<B> {
    /// Whether a step may launch before every selection is resolved: waits are
    /// deferred over the whole token, so copies run beside launched work, and
    /// the routed groups are not all resident anyway.
    pub(super) fn may_launch_early(&self) -> bool {
        self.token_deferral_open()
            && matches!(
                self.stage_synchronization(),
                StageSynchronization::Deferred { experts: true, .. }
            )
            && !self.weights.routed_resident()
    }

    /// Whether these actions leave something to launch while something else is
    /// copied, and the activation store has room to keep the contributions.
    fn launches_early(&self, operation: usize, actions: &[SchedulerAction]) -> bool {
        let Some(p) = self
            .plan
            .operations()
            .get(operation)
            .and_then(|operation| operation.expert_execution())
        else {
            return false;
        };
        let selected = actions.iter().filter(|action| is_prepare(action)).count();
        let resident = actions.iter().filter(|action| is_resident(action)).count();
        if resident == selected || (resident == 0 && p.shared_group().is_none()) {
            return false;
        }
        let room = self
            .activation_store
            .available_bytes()
            .saturating_add(self.activation_store.retiring_bytes());
        u64::try_from(selected)
            .ok()
            .and_then(|selected| {
                early_launch_bytes(selected, p.hidden_size(), p.intermediate_size())
            })
            .is_some_and(|needed| needed <= room)
    }
}

impl crate::TokenExecution {
    /// `route_and_execute_stage` when the step may launch early. A decision
    /// that gives nothing to gain is resolved and executed as always.
    pub(super) fn route_and_launch_early<B: ModelBackend>(
        &mut self,
        runtime: &mut Runtime<B>,
        (router, routed): (usize, usize),
        input: ActivationId,
        stage: RoutingStage,
    ) -> Result<(RoutingDecision, SchedulerActionOutcome), RuntimeError> {
        let mut scope = RoutingScope::open(runtime);
        let begun = match self.decide_prefix(runtime, (router, routed), input, &mut scope, stage) {
            Ok((decision, layer)) => {
                match self.begin_resolution(runtime, (router, routed), input, &decision, layer) {
                    Ok(actions) => Ok((decision, actions)),
                    Err(e) => Err(e),
                }
            }
            Err(e) => Err(e),
        };
        let (decision, actions) = match begun {
            Ok(v) => v,
            Err(e) => {
                let quarantined = runtime.activation_store.quarantined_bytes();
                self.close_routing(
                    runtime,
                    (router, routed),
                    scope,
                    quarantined,
                    (false, Some(&e)),
                );
                return Err(e);
            }
        };
        if !runtime.launches_early(routed, &actions) {
            let resolved = self.resolve_all(runtime, router, actions, &mut scope);
            let quarantined = runtime.activation_store.quarantined_bytes();
            self.close_routing(
                runtime,
                (router, routed),
                scope,
                quarantined,
                (resolved.is_ok(), resolved.as_ref().err()),
            );
            return match resolved {
                Ok(()) => self.execute_routed(runtime, routed, input, decision),
                Err(e) => Err(e),
            };
        }
        let outcome =
            self.launch_early(runtime, (router, routed), input, &decision, actions, scope);
        match outcome {
            Ok(v) => Ok((decision, v)),
            Err(e) => {
                self.summary.failed = true;
                Err(e)
            }
        }
    }

    /// Launches the resident experts and the shared one, resolves and launches
    /// the others in resolution order, adds the contributions and ends the
    /// stage. Protection is cleared only after the stage's barrier.
    fn launch_early<B: ModelBackend>(
        &mut self,
        runtime: &mut Runtime<B>,
        (router, routed): (usize, usize),
        input: ActivationId,
        decision: &RoutingDecision,
        mut actions: Vec<SchedulerAction>,
        scope: RoutingScope,
    ) -> Result<SchedulerActionOutcome, RuntimeError> {
        let execution = self.summary.execution;
        // Before the stage: the required groups, then the resident selections,
        // then the others. Stable, so each class keeps the resolution order.
        actions.sort_by_key(|action| match action {
            _ if is_resident(action) => 1,
            _ if is_prepare(action) => 2,
            _ => 0,
        });
        let selected = actions.iter().filter(|action| is_prepare(action)).count();
        let resident = actions.iter().filter(|action| is_resident(action)).count();
        let required = actions.len().saturating_sub(selected);
        let mut actions = actions.into_iter();
        let mut resolution = Resolution {
            scope,
            router,
            failure: None,
            unresolved: selected,
            resolution_failed: false,
        };
        for action in actions.by_ref().take(required) {
            self.resolve_step(runtime, action, &mut resolution);
        }
        // The activation store holds what the prefix left; from here its
        // quarantine is the stage's.
        let before = runtime.activation_store.quarantined_bytes();
        let mut m = ExpertMeasurements::default();
        let mut stage = None;
        if resolution.failure.is_none() {
            match runtime.begin_early_stage(routed, execution, input, decision) {
                Ok(v) => stage = Some(v),
                Err(e) => {
                    resolution.failure = Some(e);
                    runtime.emit_expert_terminal(routed, execution, &m, false);
                }
            }
        }
        if stage.is_some() {
            runtime.open_expert_deferral();
        }
        for action in actions.by_ref().take(resident) {
            self.resolve_and_launch(runtime, action, &mut resolution, &mut stage, &mut m);
        }
        if let Some(stage) = stage.as_mut()
            && resolution.failure.is_none()
            && let Some(shared) = stage.plan.shared_group()
        {
            self.summary.expert_execution_attempted = true;
            match runtime.keep_shared(stage, shared, &mut m) {
                Ok(()) => {}
                Err(e) => resolution.failure = Some(e),
            }
        }
        for action in actions {
            self.resolve_and_launch(runtime, action, &mut resolution, &mut stage, &mut m);
        }
        runtime.payloads.finish_prefetch();
        let Resolution {
            scope,
            failure,
            unresolved,
            resolution_failed,
            ..
        } = resolution;
        self.close_routing(
            runtime,
            (router, routed),
            scope,
            before,
            (
                unresolved == 0 && !resolution_failed,
                failure.as_ref().filter(|_| resolution_failed),
            ),
        );
        let outcome = match stage {
            Some(mut stage) => {
                let row = match failure {
                    Some(e) => Err(e),
                    None => runtime.add_kept(&mut stage, &mut m),
                };
                let outcome = runtime.finish_expert_stage(
                    (routed, execution, stage.plan),
                    row,
                    (&mut stage.slots, &mut stage.kept),
                    before,
                    &mut m,
                );
                self.record_experts(&m);
                outcome
            }
            None => Err(match failure {
                Some(e) => e,
                None => contract(routed),
            }),
        };
        runtime.weights.clear_weight_protection();
        outcome
    }

    /// One action of the decision; after a failure it is only observed.
    fn resolve_step<B: ModelBackend>(
        &mut self,
        runtime: &mut Runtime<B>,
        action: SchedulerAction,
        resolution: &mut Resolution,
    ) -> bool {
        let prepare = is_prepare(&action);
        let attempt = resolution.failure.is_none();
        match self.resolve_action(
            runtime,
            resolution.router,
            action,
            attempt,
            &mut resolution.scope,
        ) {
            Ok(()) => {
                if prepare && attempt {
                    resolution.unresolved = resolution.unresolved.saturating_sub(1);
                }
                attempt
            }
            Err(e) => {
                resolution.failure = Some(e);
                resolution.resolution_failed = true;
                false
            }
        }
    }

    /// Resolves one selected group and launches its expert.
    fn resolve_and_launch<B: ModelBackend>(
        &mut self,
        runtime: &mut Runtime<B>,
        action: SchedulerAction,
        resolution: &mut Resolution,
        stage: &mut Option<EarlyStage>,
        m: &mut ExpertMeasurements,
    ) {
        let group = match &action {
            SchedulerAction::PrepareSelectedGroup { selection, .. } => selection.group(),
            _ => return,
        };
        if !self.resolve_step(runtime, action, resolution) {
            return;
        }
        let Some(stage) = stage.as_mut() else {
            return;
        };
        match runtime.validate_expert_group(stage.operation, stage.plan, group, false) {
            Ok(()) => {}
            Err(e) => {
                resolution.failure = Some(e);
                return;
            }
        }
        self.summary.expert_execution_attempted = true;
        match runtime.keep_selected(stage, group, m) {
            Ok(()) => {}
            Err(e) => resolution.failure = Some(e),
        }
    }
}

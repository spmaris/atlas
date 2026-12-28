//! The experts of one layer for many prompt rows at once.
//!
//! Every expert that a row chose is loaded once and multiplied over all rows
//! that chose it. Experts run in ascending candidate order and the shared
//! expert last, so each row's sum takes its terms in the same order as in
//! `build_experts`, and the bits are the same.

use super::grouped_buffers::GroupShape;
use super::*;

/// One prompt row whose experts are decided and have still to run.
pub(in crate::runtime) struct GroupedRow<'a> {
    pub(in crate::runtime) token: &'a mut crate::TokenExecution,
    pub(in crate::runtime) input: ActivationId,
    pub(in crate::runtime) decision: RoutingDecision,
    /// The decision time its uses are replayed at (`set_decision_time`).
    pub(in crate::runtime) replay: Option<u64>,
}

/// An error and the index of the row it belongs to.
pub(super) type RowError = (usize, RuntimeError);

/// The routed operation that is running, and its router.
#[derive(Clone, Copy)]
pub(super) struct Site {
    pub(super) router: usize,
    pub(super) op: usize,
    pub(super) layer: u32,
    pub(super) plan: ExpertPlan,
}

impl<B> Runtime<B>
where
    B: ModelBackend,
{
    /// How many of `rows` rows fit the activation store in one slice. Zero when
    /// the operation's experts have no grouped form.
    pub(in crate::runtime) fn grouped_slice_rows(&self, op: usize, rows: usize) -> usize {
        let plan = self.plan.operations().get(op);
        let shape = plan
            .and_then(|operation| operation.expert_execution())
            .and_then(|plan| GroupShape::new(plan, self.qat_mode()));
        let free = self
            .activation_store
            .available_bytes()
            .saturating_add(self.activation_store.retiring_bytes());
        shape.map_or(0, |shape| shape.rows_within(free, rows))
    }

    /// Runs the experts of `op` for `rows`, at most `slice_rows` rows at a time,
    /// and returns one output per row. On an error nothing it allocated is left.
    pub(in crate::runtime) fn execute_grouped_experts(
        &mut self,
        (router, op): (usize, usize),
        rows: &mut [GroupedRow<'_>],
        slice_rows: usize,
    ) -> Result<Vec<ActivationId>, RowError> {
        let mut outputs = Vec::with_capacity(rows.len());
        let result = self.run_slices((router, op), rows, slice_rows, &mut outputs);
        self.weights.set_decision_time(None);
        match result {
            Ok(()) => Ok(outputs),
            Err((row, primary)) => {
                if let Some(failed) = rows.get_mut(row) {
                    failed.token.summary.failed = true;
                }
                Err((row, self.drain_group_after(&mut outputs, primary)))
            }
        }
    }

    fn run_slices(
        &mut self,
        (router, op): (usize, usize),
        rows: &mut [GroupedRow<'_>],
        slice_rows: usize,
        outputs: &mut Vec<ActivationId>,
    ) -> Result<(), RowError> {
        let mut site = None;
        for (index, row) in rows.iter_mut().enumerate() {
            row.token.summary.expert_execution_attempted = true;
            let input = OperationInput::Activation {
                execution: row.token.summary.execution,
                activation: row.input,
            };
            match self.validate_expert_decision(op, input, &row.decision) {
                Ok((plan, layer, _)) => {
                    site = Some(Site {
                        router,
                        op,
                        layer,
                        plan,
                    });
                }
                Err(error) => return Err((index, error)),
            }
        }
        let site = match site {
            Some(value) if slice_rows > 0 => value,
            Some(_) | None => return Err((0, contract(op))),
        };
        match self.prepare_required_groups(site, &mut rows[0]) {
            Ok(()) => {}
            Err(error) => return Err((0, error)),
        }
        for row in rows.iter() {
            self.weights.set_decision_time(row.replay);
            self.weights
                .record_decision_uses(row.decision.selections().map(|one| one.group()));
        }
        self.weights.set_decision_time(None);
        match self.count_selections(site, rows) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        for (index, slice) in rows.chunks_mut(slice_rows).enumerate() {
            match self.run_slice(site, slice) {
                Ok(done) => outputs.extend(done),
                Err((row, error)) => return Err((index * slice_rows + row, error)),
            }
        }
        Ok(())
    }

    /// Loads the operation's required groups, on the account of the first row,
    /// and checks the shared expert before anything is launched.
    fn prepare_required_groups(
        &mut self,
        site: Site,
        row: &mut GroupedRow<'_>,
    ) -> Result<(), RuntimeError> {
        let input = OperationInput::Activation {
            execution: row.token.summary.execution,
            activation: row.input,
        };
        let actions = match self.next_actions(site.op, Some(input), Some(&row.decision)) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        for action in actions {
            if !matches!(
                action,
                SchedulerAction::EnsureHost { .. } | SchedulerAction::EnsureDevice { .. }
            ) {
                continue;
            }
            let mut measurements = crate::RoutingMeasurements::default();
            let prepared = self.execute_router_scheduler_action(action, &mut measurements);
            row.token.record_router(measurements);
            match prepared {
                Ok(_) => {}
                Err(error) => return Err(error),
            }
        }
        match site.plan.shared_group() {
            Some(shared) => self.validate_expert_group(site.op, site.plan, shared, true),
            None => Ok(()),
        }
    }

    /// Counts every selection for its row and queues the reads that are still
    /// missing. Only the first row of an expert finds it where it lies now; the
    /// later ones find it on the device, as rows run one after another do.
    fn count_selections(
        &mut self,
        site: Site,
        rows: &mut [GroupedRow<'_>],
    ) -> Result<(), RowError> {
        let mut seen = BTreeSet::new();
        let mut absent = Vec::new();
        for (index, row) in rows.iter_mut().enumerate() {
            let execution = row.token.summary.execution;
            for selection in row.decision.selections() {
                let group = selection.group();
                let source = if seen.insert(group) {
                    match self.work_for_expert(site.op, group) {
                        Ok(work) => work.initial_source(),
                        Err(error) => return Err((index, error)),
                    }
                } else {
                    crate::WeightSource::DeviceResidentHit
                };
                if source == crate::WeightSource::StorageLoad {
                    absent.push(group);
                }
                row.token.selected(source);
                tracing::info!(
                    execution_trace_id = execution.execution_trace_id().value(),
                    token_id = execution.token_id().value(),
                    token_position = execution.token_position().value(),
                    operation_index = site.op,
                    routing_operation_index = site.router,
                    layer = site.layer,
                    group_id = group.value(),
                    selection_rank = selection.rank(),
                    raw_router_score = f64::from(selection.raw_score()),
                    normalized_routing_weight = selection.normalized_weight().map(f64::from),
                    "expert selected"
                );
            }
        }
        self.prefetch_group_payloads(&absent);
        self.order_waiting_reads(site.op);
        Ok(())
    }

    /// What loading `group` takes from where it lies now.
    pub(super) fn work_for_expert(
        &self,
        op: usize,
        group: WeightGroupId,
    ) -> Result<crate::SelectedWeightWork, RuntimeError> {
        let state = match self.weights.residency.state(group) {
            Some(value) => value,
            None => return Err(RuntimeError::UnknownWeightGroup { group }),
        };
        match crate::scheduler::work_from_tiers(op, group, state.host(), state.device()) {
            Ok(work) => Ok(work),
            Err(error) => Err(RuntimeError::Scheduler(error)),
        }
    }
}

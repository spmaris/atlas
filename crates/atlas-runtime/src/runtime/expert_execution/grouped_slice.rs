//! One slice of grouped prompt rows: from the input rows, expert after expert,
//! to one finished output per row.

use super::grouped::{GroupedRow, RowError, Site};
use super::grouped_buffers::{GroupShape, SliceBuffers};
use super::grouped_projection::BlockRows;
use super::*;
use atlas_backend::MAX_EXPERT_ROWS;

/// One expert with the rows that chose it, in row order.
struct ChosenExpert {
    group: WeightGroupId,
    rows: Vec<(u32, ExpertSelection)>,
}

/// A row of the slice and its routing weight; `None` for the shared expert.
type Pick = (u32, Option<f32>);

impl<B> Runtime<B>
where
    B: ModelBackend,
{
    /// One slice from its inputs to its outputs, with one barrier at the end.
    pub(super) fn run_slice(
        &mut self,
        site: Site,
        rows: &mut [GroupedRow<'_>],
    ) -> Result<Vec<ActivationId>, RowError> {
        #[cfg(test)]
        self.stage_sync.grouped_slices.push(rows.len());
        let before = self.activation_store.quarantined_bytes();
        let mut m = ExpertMeasurements::default();
        let mut owned = Vec::new();
        let mut outputs = Vec::with_capacity(rows.len());
        self.open_expert_deferral();
        let built = self.build_slice(site, rows, &mut owned, &mut outputs, &mut m);
        let result = match built {
            Err((row, primary)) => {
                owned.append(&mut outputs);
                let primary = self.drain_group_after(&mut owned, primary);
                self.flush_after_failure(site.op, &mut m);
                Err((row, primary))
            }
            Ok(()) => {
                let drained = self.drain_group(&mut owned, None);
                let flushed = self.flush_deferred(site.op, &mut m);
                let primary = match (drained, flushed) {
                    (Some(primary), Ok(())) => Some(primary),
                    (Some(primary), Err(flush)) => {
                        tracing::error!(error = %flush, "deferred barrier failed after an expert cleanup failure");
                        Some(primary)
                    }
                    (None, Err(flush)) => Some(flush),
                    (None, Ok(())) => None,
                };
                match primary {
                    Some(primary) => Err((0, self.drain_group_after(&mut outputs, primary))),
                    None => Ok(outputs),
                }
            }
        };
        self.close_expert_deferral();
        m.quarantined_bytes = self
            .activation_store
            .quarantined_bytes()
            .saturating_sub(before);
        m.cleanup = if m.quarantined_bytes > 0 {
            crate::CleanupStatus::Quarantined
        } else if result.as_ref().err().is_some_and(|(_, error)| {
            matches!(
                error,
                RuntimeError::ExpertCleanup { .. }
                    | RuntimeError::ActivationCleanup { .. }
                    | RuntimeError::ActivationRelease { .. }
            )
        }) {
            crate::CleanupStatus::Failed
        } else {
            crate::CleanupStatus::Released
        };
        let row_count = rows.len();
        if let Some(first) = rows.first_mut() {
            self.emit_grouped_terminal(site, first, row_count, &m, result.is_ok());
            first.token.record_grouped_experts(&m);
        }
        if result.is_ok() {
            for row in rows {
                let experts = u64::try_from(row.decision.selections().len()).unwrap_or(u64::MAX);
                row.token.count_executed_experts(experts);
            }
        }
        result
    }

    fn build_slice(
        &mut self,
        site: Site,
        rows: &mut [GroupedRow<'_>],
        owned: &mut Vec<ActivationId>,
        outputs: &mut Vec<ActivationId>,
        m: &mut ExpertMeasurements,
    ) -> Result<(), RowError> {
        let op = site.op;
        let shape = match GroupShape::new(site.plan, self.qat_mode()) {
            Some(value) => value,
            None => return Err((0, contract(op))),
        };
        let execution = rows[0].token.summary.execution;
        let inputs: Vec<ActivationId> = rows.iter().map(|row| row.input).collect();
        let input = match self.gather_inputs((op, execution), shape, &inputs, owned, m) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let buffers =
            match self.allocate_slice((op, execution), shape, input, inputs.len(), owned, m) {
                Ok(value) => value,
                Err(error) => return Err((0, error)),
            };
        // Whether a row's sum has its first term.
        let mut begun = vec![false; rows.len()];
        let chosen = match self.chosen_experts(op, rows) {
            Ok(value) => value,
            Err(error) => return Err((0, error)),
        };
        for expert in chosen {
            let (first, selection) = match expert.rows.first() {
                Some(&(row, selection)) => (row as usize, selection),
                None => return Err((0, contract(op))),
            };
            let lead = match rows.get_mut(first) {
                Some(value) => value,
                None => return Err((0, contract(op))),
            };
            match self.prepare_expert(site, lead.token, selection) {
                Ok(()) => {}
                Err(error) => return Err((first, error)),
            }
            let mut picks: Vec<Pick> = Vec::with_capacity(expert.rows.len());
            for &(row, selection) in &expert.rows {
                match routing_weight(site.plan, selection) {
                    Some(weight) => picks.push((row, Some(weight))),
                    None => return Err((row as usize, contract(op))),
                }
            }
            match self.run_expert((op, expert.group), &buffers, &picks, &mut begun, m) {
                Ok(()) => {}
                Err(error) => return Err(error),
            }
            self.weights
                .release_kept(std::iter::repeat_n(expert.group, expert.rows.len()));
            tracing::info!(
                operation_index = op,
                layer = site.layer,
                group_id = expert.group.value(),
                rows = expert.rows.len(),
                "grouped expert execution finished"
            );
        }
        if let Some(shared) = site.plan.shared_group() {
            let picks: Vec<Pick> = (0_u32..).take(rows.len()).map(|row| (row, None)).collect();
            match self.run_expert((op, shared), &buffers, &picks, &mut begun, m) {
                Ok(()) => {}
                Err(error) => return Err(error),
            }
        }
        for (index, row) in rows.iter().enumerate() {
            let at = (op, row.token.summary.execution);
            match self.finish_row(at, &buffers, index, outputs, m) {
                Ok(()) => {}
                Err(error) => return Err((index, error)),
            }
        }
        Ok(())
    }

    /// The experts of the slice in ascending candidate order.
    fn chosen_experts(
        &self,
        op: usize,
        rows: &[GroupedRow<'_>],
    ) -> Result<Vec<ChosenExpert>, RuntimeError> {
        let operation = self.plan.operations().get(op);
        let ordinals: BTreeMap<WeightGroupId, usize> =
            match operation.and_then(|operation| operation.routed_weight_groups()) {
                Some(routed) => routed.candidates().zip(0..).collect(),
                None => return Err(contract(op)),
            };
        let mut chosen: BTreeMap<usize, ChosenExpert> = BTreeMap::new();
        for (index, row) in (0_u32..).zip(rows) {
            for selection in row.decision.selections() {
                let group = selection.group();
                match ordinals.get(&group) {
                    Some(&ordinal) => chosen
                        .entry(ordinal)
                        .or_insert_with(|| ChosenExpert {
                            group,
                            rows: Vec::new(),
                        })
                        .rows
                        .push((index, selection)),
                    None => return Err(contract(op)),
                }
            }
        }
        Ok(chosen.into_values().collect())
    }

    /// Brings one expert to the device, on the account of the first row that
    /// chose it, and records that launches will read it.
    fn prepare_expert(
        &mut self,
        site: Site,
        token: &mut crate::TokenExecution,
        selection: ExpertSelection,
    ) -> Result<(), RuntimeError> {
        let execution = token.summary.execution;
        let group = selection.group();
        let mut measurements = crate::PreparationMeasurements::default();
        let admitted = self.admit_arrived_reads(site.op, execution, &mut measurements);
        token.record_preparation(measurements);
        match admitted {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        // Admission may have brought it into the host store just now.
        let work = match self.work_for_expert(site.op, group) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let outcome =
            self.resolve_selected_weights(site.op, execution, site.layer, selection, work);
        token.record_preparation(outcome.observation.measurements);
        token.cleanup(outcome.observation.cleanup);
        token.quarantine(outcome.observation.quarantined_bytes);
        crate::observability::emit_resolution(site.router, &outcome.observation);
        // The plan has checked the projections of every candidate, and loading
        // the group its stored contents.
        outcome.result
    }

    /// One expert over all rows of the slice that chose it, added to their sums.
    pub(super) fn run_expert(
        &mut self,
        (op, group): (usize, WeightGroupId),
        buffers: &SliceBuffers,
        picks: &[Pick],
        begun: &mut [bool],
        m: &mut ExpertMeasurements,
    ) -> Result<(), RowError> {
        // Before the first launch that reads the weights, so that a failure of
        // a later one leaves the group recorded.
        self.mark_weight_group_launched(group);
        for piece in picks.chunks(MAX_EXPERT_ROWS) {
            let first = piece.first().map_or(0, |&(row, _)| row as usize);
            match self.run_piece((op, group), buffers, piece, begun, m) {
                Ok(()) => {}
                Err(error) => return Err((first, error)),
            }
        }
        Ok(())
    }

    fn run_piece(
        &mut self,
        (op, group): (usize, WeightGroupId),
        buffers: &SliceBuffers,
        piece: &[Pick],
        begun: &mut [bool],
        m: &mut ExpertMeasurements,
    ) -> Result<(), RuntimeError> {
        let shape = buffers.shape;
        let rows: Vec<u32> = piece.iter().map(|&(row, _)| row).collect();
        let weights: Option<Vec<f32>> = piece.iter().map(|&(_, weight)| weight).collect();
        let source = BlockRows {
            block: buffers.input,
            total: buffers.rows,
            columns: shape.hidden,
            rows: &rows,
        };
        for (role, target) in [
            (TensorRole::ExpertGateWeight, buffers.gate),
            (TensorRole::ExpertUpWeight, buffers.up),
        ] {
            let projection = (role, shape.intermediate, target);
            match self.project_rows((op, group), shape, source, projection, m) {
                Ok(()) => {}
                Err(error) => return Err(error),
            }
        }
        let before_down = weights.as_deref().filter(|_| !shape.weight_after_down);
        match self.gated_rows(op, buffers, rows.len(), before_down, m) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        let product = match self.quantize_product(op, buffers, rows.len(), m) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let within: Vec<u32> = (0_u32..).take(rows.len()).collect();
        let source = BlockRows {
            block: product,
            total: rows.len() as u64,
            columns: shape.intermediate,
            rows: &within,
        };
        let projection = (TensorRole::ExpertDownWeight, shape.hidden, buffers.down);
        match self.project_rows((op, group), shape, source, projection, m) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        let contributions = match (weights.as_deref(), buffers.weighted) {
            (Some(weights), Some(weighted)) => {
                match self.weigh_rows(op, buffers, weights, weighted, m) {
                    Ok(()) => weighted,
                    Err(error) => return Err(error),
                }
            }
            (Some(_) | None, _) => buffers.down,
        };
        self.add_to_sums(op, buffers, contributions, &rows, begun, m)
    }

    fn emit_grouped_terminal(
        &self,
        site: Site,
        first: &GroupedRow<'_>,
        rows: usize,
        m: &ExpertMeasurements,
        success: bool,
    ) {
        let execution = first.token.summary.execution;
        tracing::info!(
            execution_trace_id = execution.execution_trace_id().value(),
            token_position = execution.token_position().value(),
            operation_index = site.op,
            layer = site.layer,
            rows,
            backend_kind = self.device_memory.device().backend().name(),
            device_ordinal = self.device_memory.device().ordinal(),
            result = if success { "completed" } else { "failed" },
            execution_nanoseconds = m.execution_nanoseconds,
            synchronization_nanoseconds = m.synchronization_nanoseconds,
            barrier_nanoseconds = m.barrier_nanoseconds,
            quarantined_bytes = m.quarantined_bytes,
            cleanup = ?m.cleanup,
            "grouped expert operation finished"
        );
    }
}

impl crate::TokenExecution {
    fn record_grouped_experts(&mut self, m: &ExpertMeasurements) {
        let summary = &mut self.summary;
        for (total, value) in [
            (&mut summary.execution_nanoseconds, m.execution_nanoseconds),
            (
                &mut summary.synchronization_nanoseconds,
                m.synchronization_nanoseconds,
            ),
            (&mut summary.barrier_nanoseconds, m.barrier_nanoseconds),
        ] {
            crate::observability::add_time(total, value, &mut summary.measurement_saturated);
        }
        summary.measurement_saturated |= m.measurement_saturated;
        self.cleanup(m.cleanup);
        self.quarantine(m.quarantined_bytes);
    }

    fn count_executed_experts(&mut self, experts: u64) {
        crate::observability::add(
            &mut self.summary.executed_expert_count,
            experts,
            &mut self.summary.measurement_saturated,
        );
    }
}

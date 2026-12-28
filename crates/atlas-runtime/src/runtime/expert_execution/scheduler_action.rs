use super::*;

impl<B> Runtime<B>
where
    B: ModelBackend,
{
    /// Executes the selected expert contributions in ascending candidate order and
    /// then the declared shared expert, summing them into one F32 row. No
    /// auxiliary or residual path is implied, and this method never loads or
    /// evicts weights.
    pub fn execute_expert_scheduler_action(
        &mut self,
        action: SchedulerAction,
        m: &mut ExpertMeasurements,
    ) -> Result<SchedulerActionOutcome, RuntimeError> {
        match action {
            SchedulerAction::ExecuteRouted {
                operation_index,
                input,
                decision,
            } => {
                let before = self.activation_store.quarantined_bytes();
                let mut slots = [None; EXPERT_SLOTS];
                let execution = input.execution();
                let checked = self.validate_expert_input(operation_index, input, &decision);
                let (p, layer, activation) = match checked {
                    Ok(v) => v,
                    Err(e) => {
                        self.emit_expert_terminal(operation_index, execution, m, false);
                        return Err(e);
                    }
                };
                self.open_expert_deferral();
                let result = self.build_experts(
                    operation_index,
                    execution,
                    p,
                    layer,
                    activation,
                    &decision,
                    &mut slots,
                    m,
                );
                self.finish_expert_stage(
                    (operation_index, execution, p),
                    result,
                    (&mut slots, &mut []),
                    before,
                    m,
                )
            }
            action => self.execute_scheduler_action(action),
        }
    }

    /// The end of the expert stage, from the result of building its final row:
    /// the temporaries are drained, one barrier passes, the row is published
    /// and the operation is reported.
    pub(super) fn finish_expert_stage(
        &mut self,
        (operation_index, execution, p): (usize, ExecutionContext, ExpertPlan),
        result: Result<Pending<B::Allocation>, RuntimeError>,
        (slots, kept): (
            &mut [Option<ActivationId>; EXPERT_SLOTS],
            &mut [Option<ActivationId>],
        ),
        before: u64,
        m: &mut ExpertMeasurements,
    ) -> Result<SchedulerActionOutcome, RuntimeError> {
        let result = match result {
            Err(primary) => {
                let drained = self.drain_experts(slots, Some(primary));
                let drained = self.drain_experts(kept, drained);
                self.flush_after_failure(operation_index, m);
                Err(match drained {
                    Some(e) => e,
                    None => contract(operation_index),
                })
            }
            Ok(pending) => {
                let drained = self.drain_experts(slots, None);
                let drained = self.drain_experts(kept, drained);
                // The final output was launched without a wait: the
                // barrier must pass before it is published.
                let flushed = self.flush_deferred(operation_index, m);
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
                    Some(primary) => Err(cleanup_staged_activation(
                        &mut self.activation_store,
                        &mut self.device_memory,
                        pending.id,
                        pending.staged,
                        primary,
                        execution,
                        operation_index,
                    )),
                    None => match self.publish_expert(operation_index, execution, pending) {
                        Ok(activation) => Ok(SchedulerActionOutcome::Executed {
                            operation_index,
                            activation,
                            logical_dtype: StoredDType::F32,
                            shape: [1, p.hidden_size()],
                            byte_len: p.hidden_size() * 4,
                        }),
                        Err(e) => Err(e),
                    },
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
        } else if result.as_ref().err().is_some_and(|e| {
            matches!(
                e,
                RuntimeError::ExpertCleanup { .. }
                    | RuntimeError::ActivationCleanup { .. }
                    | RuntimeError::ActivationRelease { .. }
            )
        }) {
            crate::CleanupStatus::Failed
        } else if m.allocated_outputs > 0 {
            crate::CleanupStatus::Released
        } else {
            crate::CleanupStatus::NotNeeded
        };
        self.emit_expert_terminal(operation_index, execution, m, result.is_ok());
        result
    }

    /// The decision's selections in the order their contributions are added,
    /// each with its candidate ordinal.
    pub(super) fn ordered_selections(
        &self,
        op: usize,
        decision: &RoutingDecision,
    ) -> Result<Vec<(usize, ExpertSelection)>, RuntimeError> {
        // The reference sums the selected experts into an F32 row in ascending
        // expert order, whatever their rank (the oracle loops expert ids upward).
        // Each expert is independent, so execution order cannot change a result,
        // but the F32 accumulation order does: contributions are executed and
        // added in ascending candidate ordinal, not in rank order. The shared
        // expert, which the reference adds after the routed loop, follows last.
        // Per-expert evidence stays keyed by rank.
        let candidates: Vec<WeightGroupId> = match self
            .plan
            .operations()
            .get(op)
            .and_then(|operation| operation.routed_weight_groups())
        {
            Some(routed) => routed.candidates().collect(),
            None => return Err(contract(op)),
        };
        let mut ordered: Vec<(usize, ExpertSelection)> =
            Vec::with_capacity(decision.selections().len());
        for selection in decision.selections() {
            match candidates.iter().position(|id| *id == selection.group()) {
                Some(ordinal) => ordered.push((ordinal, selection)),
                None => return Err(contract(op)),
            }
        }
        ordered.sort_by_key(|(ordinal, _)| *ordinal);
        Ok(ordered)
    }

    /// The contribution of one routed expert, with its log line and count.
    #[allow(
        clippy::too_many_arguments,
        reason = "explicit operation context and bounded temporary ownership"
    )]
    pub(super) fn selected_contribution(
        &mut self,
        op: usize,
        e: ExecutionContext,
        p: ExpertPlan,
        layer: u32,
        input: ActivationId,
        (candidate_ordinal, selection): (usize, ExpertSelection),
        slots: &mut [Option<ActivationId>; EXPERT_SLOTS],
        m: &mut ExpertMeasurements,
    ) -> Result<ActivationId, RuntimeError> {
        let before_exec = m.execution_nanoseconds;
        let before_sync = m.synchronization_nanoseconds;
        let scale = match routing_weight(p, selection) {
            Some(v) => v,
            None => return Err(contract(op)),
        };
        let result =
            self.build_contribution(op, e, p, input, selection.group(), Some(scale), slots, m);
        tracing::info!(
            execution_trace_id = e.execution_trace_id().value(),
            token_id = e.token_id().value(),
            token_position = e.token_position().value(),
            operation_index = op,
            layer,
            group_id = selection.group().value(),
            selection_rank = selection.rank(),
            candidate_ordinal,
            raw_router_score = f64::from(selection.raw_score()),
            normalized_routing_weight = selection.normalized_weight().map(f64::from),
            backend_kind = self.device_memory.device().backend().name(),
            device_ordinal = self.device_memory.device().ordinal(),
            execution_nanoseconds = m.execution_nanoseconds.saturating_sub(before_exec),
            synchronization_nanoseconds = m.synchronization_nanoseconds.saturating_sub(before_sync),
            result = if result.is_ok() {
                "contribution_ready"
            } else {
                "failed"
            },
            execution_source = "device_resident",
            expert_execution = true,
            "expert execution finished"
        );
        let contribution = match result {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        crate::observability::add(&mut m.executed_experts, 1, &mut m.measurement_saturated);
        Ok(contribution)
    }

    /// The contribution of the shared expert, with its log line.
    #[allow(
        clippy::too_many_arguments,
        reason = "explicit operation context and bounded temporary ownership"
    )]
    pub(super) fn shared_contribution(
        &mut self,
        op: usize,
        e: ExecutionContext,
        p: ExpertPlan,
        layer: u32,
        input: ActivationId,
        shared: WeightGroupId,
        slots: &mut [Option<ActivationId>; EXPERT_SLOTS],
        m: &mut ExpertMeasurements,
    ) -> Result<ActivationId, RuntimeError> {
        let before_exec = m.execution_nanoseconds;
        let before_sync = m.synchronization_nanoseconds;
        // Weight 1.0: no Scale stage runs, rather than multiplying by one.
        let result = self.build_contribution(op, e, p, input, shared, None, slots, m);
        tracing::info!(
            execution_trace_id = e.execution_trace_id().value(),
            token_id = e.token_id().value(),
            token_position = e.token_position().value(),
            operation_index = op,
            layer,
            group_id = shared.value(),
            shared_expert = true,
            backend_kind = self.device_memory.device().backend().name(),
            device_ordinal = self.device_memory.device().ordinal(),
            execution_nanoseconds = m.execution_nanoseconds.saturating_sub(before_exec),
            synchronization_nanoseconds = m.synchronization_nanoseconds.saturating_sub(before_sync),
            result = if result.is_ok() {
                "contribution_ready"
            } else {
                "failed"
            },
            execution_source = "device_resident",
            expert_execution = true,
            "shared expert execution finished"
        );
        // Not counted in `executed_experts`: that counts routed selections.
        result
    }

    /// Stages the final row from the accumulated contributions.
    pub(super) fn final_expert_row(
        &mut self,
        op: usize,
        e: ExecutionContext,
        p: ExpertPlan,
        slots: &[Option<ActivationId>; EXPERT_SLOTS],
        m: &mut ExpertMeasurements,
    ) -> Result<Pending<B::Allocation>, RuntimeError> {
        let acc = match slots[5] {
            Some(v) => v,
            None => return Err(contract(op)),
        };
        // One explicit final staging copy avoids exposing the final output if a
        // later temporary release fails. No activation pooling is involved.
        // Under a quantized-input policy the reference casts the summed row to BF16.
        let round = self.rounds_to_bf16();
        self.stage_expert(op, e, Work::Scale(acc, p.hidden_size(), 1.), round, m)
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "explicit operation context and bounded temporary ownership"
    )]
    fn build_experts(
        &mut self,
        op: usize,
        e: ExecutionContext,
        p: ExpertPlan,
        layer: u32,
        input: ActivationId,
        decision: &RoutingDecision,
        slots: &mut [Option<ActivationId>; EXPERT_SLOTS],
        m: &mut ExpertMeasurements,
    ) -> Result<Pending<B::Allocation>, RuntimeError> {
        let ordered = match self.ordered_selections(op, decision) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        for selection in ordered {
            let contribution =
                match self.selected_contribution(op, e, p, layer, input, selection, slots, m) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
            match self.accumulate_contribution(op, e, p, contribution, slots, m) {
                Ok(()) => {}
                Err(e) => return Err(e),
            }
        }
        if let Some(shared) = p.shared_group() {
            let contribution =
                match self.shared_contribution(op, e, p, layer, input, shared, slots, m) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
            match self.accumulate_contribution(op, e, p, contribution, slots, m) {
                Ok(()) => {}
                Err(e) => return Err(e),
            }
        }
        self.final_expert_row(op, e, p, slots, m)
    }
}

use super::*;

impl<B> Runtime<B>
where
    B: LinearExecutionBackend
        + BlockScaledFp8LinearBackend
        + SiluExecutionBackend
        + MultiplyExecutionBackend
        + ScaleExecutionBackend
        + GatedProductExecutionBackend
        + ResidualExecutionBackend
        + ActivationQuantizationExecutionBackend
        + Bf16RoundingExecutionBackend,
    B: atlas_backend::PackedF4ExecutionBackend,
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
                let result = match result {
                    Err(primary) => {
                        let drained = self.drain_experts(&mut slots, Some(primary));
                        self.flush_after_failure(operation_index, m);
                        Err(match drained {
                            Some(e) => e,
                            None => contract(operation_index),
                        })
                    }
                    Ok(pending) => {
                        let drained = self.drain_experts(&mut slots, None);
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
                            None => {
                                match self.publish_expert(operation_index, execution, pending) {
                                    Ok(activation) => Ok(SchedulerActionOutcome::Executed {
                                        operation_index,
                                        activation,
                                        logical_dtype: StoredDType::F32,
                                        shape: [1, p.hidden_size()],
                                        byte_len: p.hidden_size() * 4,
                                    }),
                                    Err(e) => Err(e),
                                }
                            }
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
            action => self.execute_scheduler_action(action),
        }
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
        for (candidate_ordinal, selection) in ordered {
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
                synchronization_nanoseconds =
                    m.synchronization_nanoseconds.saturating_sub(before_sync),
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
            match self.accumulate_contribution(op, e, p, contribution, slots, m) {
                Ok(()) => {}
                Err(e) => return Err(e),
            }
        }
        if let Some(shared) = p.shared_group() {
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
                synchronization_nanoseconds =
                    m.synchronization_nanoseconds.saturating_sub(before_sync),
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
            let contribution = match result {
                Ok(v) => v,
                Err(e) => return Err(e),
            };
            match self.accumulate_contribution(op, e, p, contribution, slots, m) {
                Ok(()) => {}
                Err(e) => return Err(e),
            }
        }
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
}

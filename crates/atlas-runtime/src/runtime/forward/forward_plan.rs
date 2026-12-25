use super::prefill_batch::PlanCursor;
use super::*;

impl<B> Runtime<B>
where
    B: ModelBackend,
{
    /// Walks the plan from `cursor`. With `prefill` the walk ends after the last attention op,
    /// the only one later positions read, retiring every slot: `Ok(None)`. Otherwise it runs to
    /// the logits: `Ok(Some((logits, token)))`. A pause at routing is `Ok(None)` with live slots.
    pub(super) fn walk_forward_plan(
        &mut self,
        (execution, token): (ExecutionContext, &mut TokenExecution),
        slots: &mut [Option<ActivationId>; 4],
        caches: Option<&[LayerCaches]>,
        prefill: bool,
        cursor: &mut PlanCursor,
    ) -> Result<Option<(ActivationId, TokenId)>, RuntimeError> {
        let operation_count = self.plan.operations().len();
        if operation_count == 0 {
            return Err(RuntimeError::ForwardContract);
        }
        for (position, operation) in self.plan.operations().iter().enumerate() {
            if operation_is_qwen4_kind(operation) {
                return Err(RuntimeError::UnsupportedOperation {
                    operation: position,
                    kind: operation.kind().clone(),
                });
            }
        }
        let stop = if prefill {
            self.plan
                .operations()
                .iter()
                .rposition(|operation| matches!(operation.kind(), OperationKind::Attention { .. }))
                .map(|last| last + 1)
        } else {
            None
        };
        let mut index = cursor.index;
        while index < operation_count {
            if stop == Some(index) {
                for slot_index in 0..slots.len() {
                    match self.retire_forward_slot(slots, slot_index, token) {
                        Ok(()) => {}
                        Err(error) => return Err(error),
                    }
                }
                return Ok(None);
            }
            let kind = match self.plan.operations().get(index) {
                Some(operation) => operation.kind().clone(),
                None => return Err(RuntimeError::ForwardContract),
            };
            match kind {
                OperationKind::TokenMix { .. } => {
                    return Err(RuntimeError::UnsupportedOperation {
                        operation: index,
                        kind,
                    });
                }
                OperationKind::Embedding => {
                    if index != 0 || slots[0].is_some() || slots[1].is_some() {
                        return Err(RuntimeError::ForwardContract);
                    }
                    let actions = match self.next_actions(
                        index,
                        Some(OperationInput::Token { execution }),
                        None,
                    ) {
                        Ok(value) => value,
                        Err(error) => return Err(error),
                    };
                    let mut output = None;
                    for action in actions {
                        match action {
                            SchedulerAction::EnsureHost { .. }
                            | SchedulerAction::EnsureDevice { .. } => {
                                match self.prepare_action_measured(action, token) {
                                    Ok(()) => {}
                                    Err(error) => return Err(error),
                                }
                            }
                            SchedulerAction::Execute { .. } => {
                                let mut measurements = self.numerical_measurements(index);
                                let res = self.execute_embedding_scheduler_action_measured(
                                    action,
                                    &mut measurements,
                                );
                                token.record_execution(measurements);
                                match res {
                                    Ok(SchedulerActionOutcome::Executed { activation, .. }) => {
                                        output = Some(activation);
                                    }
                                    Ok(_) => return Err(RuntimeError::ForwardContract),
                                    Err(error) => return Err(error),
                                }
                            }
                            _ => return Err(RuntimeError::ForwardContract),
                        }
                    }
                    slots[0] = match output {
                        Some(value) => Some(value),
                        None => return Err(RuntimeError::ForwardContract),
                    };
                    index += 1;
                }
                OperationKind::Attention { .. } => {
                    if slots[1].is_some() {
                        // Hyper-connection data flow: the mixed row (slot 2) is
                        // the sublayer input; streams and coefficients stay live.
                        let current = match (slots[0], slots[1], slots[2], slots[3]) {
                            (Some(_), Some(_), Some(mixed), None) => mixed,
                            _ => return Err(RuntimeError::ForwardContract),
                        };
                        let output = match self
                            .run_attention_operation(index, current, execution, token, caches)
                        {
                            Ok(value) => value,
                            Err(error) => return Err(error),
                        };
                        slots[3] = Some(output);
                        match self.retire_forward_slot(slots, 2, token) {
                            Ok(()) => {}
                            Err(error) => return Err(error),
                        }
                        slots[2] = slots[3].take();
                        index += 1;
                        continue;
                    }
                    // Without streams the attention output replaces the hidden row,
                    // which is only correct when the attention adds its own residual.
                    // A latent-sink attention has none: the stream operations own it.
                    if let Some(AttentionPlan::LatentSink(_)) = self
                        .plan
                        .operations()
                        .get(index)
                        .and_then(|operation| operation.attention())
                    {
                        return Err(RuntimeError::SublayerRequiresHyperConnection {
                            operation: index,
                        });
                    }
                    let current = match slots[0] {
                        Some(value) if slots[1].is_none() => value,
                        _ => return Err(RuntimeError::ForwardContract),
                    };
                    let next_activation = match self
                        .run_attention_operation(index, current, execution, token, caches)
                    {
                        Ok(value) => value,
                        Err(error) => return Err(error),
                    };
                    slots[1] = Some(next_activation);
                    match self.retire_forward_slot(slots, 0, token) {
                        Ok(()) => {}
                        Err(error) => return Err(error),
                    }
                    slots[0] = slots[1].take();
                    index += 1;
                }
                OperationKind::StreamMix { .. } => {
                    // Slot 1 holds the mix a previous sublayer left behind, if any.
                    let input = match streams_input(execution, slots) {
                        Ok(value) => value,
                        Err(error) => return Err(error),
                    };
                    let outcome = match self.run_stream_operation(index, input, token) {
                        Ok(value) => value,
                        Err(error) => return Err(error),
                    };
                    match outcome {
                        SchedulerActionOutcome::StreamMixed {
                            mixed,
                            coefficients,
                            ..
                        } => {
                            slots[2] = Some(mixed);
                            slots[3] = Some(coefficients);
                        }
                        _ => return Err(RuntimeError::ForwardContract),
                    }
                    match self.retire_forward_slot(slots, 1, token) {
                        Ok(()) => {}
                        Err(error) => return Err(error),
                    }
                    slots[1] = slots[3].take();
                    index += 1;
                }
                OperationKind::StreamCombine { .. } => {
                    let (streams, coefficients, sublayer) =
                        match (slots[0], slots[1], slots[2], slots[3]) {
                            (Some(a), Some(b), Some(c), None) => (a, b, c),
                            _ => return Err(RuntimeError::ForwardContract),
                        };
                    let outcome = match self.run_stream_operation(
                        index,
                        OperationInput::StreamCombine {
                            execution,
                            streams,
                            coefficients,
                            sublayer,
                        },
                        token,
                    ) {
                        Ok(value) => value,
                        Err(error) => return Err(error),
                    };
                    match outcome {
                        SchedulerActionOutcome::Executed { activation, .. } => {
                            slots[3] = Some(activation);
                        }
                        _ => return Err(RuntimeError::ForwardContract),
                    }
                    // Every input is retired at its last use; each activation
                    // owns exactly one slot, so a failure is drained once.
                    // A delayed mix keeps the coefficients for the next sublayer.
                    let carries = self
                        .plan
                        .operations()
                        .get(index)
                        .and_then(|operation| operation.hyper_connection())
                        .is_some_and(|plan| {
                            plan.pre_mix_timing() == PreMixTiming::PreviousSublayer
                        });
                    let retired: &[usize] = if carries { &[2, 0] } else { &[2, 1, 0] };
                    for &slot_index in retired {
                        match self.retire_forward_slot(slots, slot_index, token) {
                            Ok(()) => {}
                            Err(error) => return Err(error),
                        }
                    }
                    slots[0] = slots[3].take();
                    index += 1;
                }
                OperationKind::NgramEmbedding { .. } => {
                    // Slot 1 stays as it is: a mix the previous sublayer left
                    // behind was computed from the streams before this layer.
                    let streams = match (slots[0], slots[2], slots[3]) {
                        (Some(value), None, None) => value,
                        _ => return Err(RuntimeError::ForwardContract),
                    };
                    let input = OperationInput::Activation {
                        execution,
                        activation: streams,
                    };
                    match self.run_stream_operation(index, input, token) {
                        Ok(SchedulerActionOutcome::Executed { activation, .. }) => {
                            slots[2] = Some(activation);
                        }
                        Ok(_) => return Err(RuntimeError::ForwardContract),
                        Err(error) => return Err(error),
                    }
                    match self.retire_forward_slot(slots, 0, token) {
                        Ok(()) => {}
                        Err(error) => return Err(error),
                    }
                    slots[0] = slots[2].take();
                    index += 1;
                }
                OperationKind::StreamCollapse => {
                    // Slot 1 holds the mix a previous sublayer left behind, if any.
                    let input = match streams_input(execution, slots) {
                        Ok(value) => value,
                        Err(error) => return Err(error),
                    };
                    let outcome = match self.run_stream_operation(index, input, token) {
                        Ok(value) => value,
                        Err(error) => return Err(error),
                    };
                    match outcome {
                        SchedulerActionOutcome::Executed { activation, .. } => {
                            slots[2] = Some(activation);
                        }
                        _ => return Err(RuntimeError::ForwardContract),
                    }
                    for slot_index in [1, 0] {
                        match self.retire_forward_slot(slots, slot_index, token) {
                            Ok(()) => {}
                            Err(error) => return Err(error),
                        }
                    }
                    slots[0] = slots[2].take();
                    index += 1;
                }
                OperationKind::Routing { layer } => {
                    let hyper_connection = slots[1].is_some();
                    let current = if hyper_connection {
                        match (slots[0], slots[2], slots[3]) {
                            (Some(_), Some(mixed), None) => mixed,
                            _ => return Err(RuntimeError::ForwardContract),
                        }
                    } else {
                        match slots[0] {
                            Some(value) if slots[1].is_none() => value,
                            _ => return Err(RuntimeError::ForwardContract),
                        }
                    };
                    let routed_index = match index.checked_add(1) {
                        Some(value) if value < operation_count => value,
                        _ => return Err(RuntimeError::ForwardContract),
                    };
                    match self.plan.operations().get(routed_index) {
                        Some(op) if op.kind() == &OperationKind::SparseExperts { layer } => {}
                        _ => return Err(RuntimeError::ForwardContract),
                    }
                    let outcome =
                        match self.routed_step(token, cursor, index, routed_index, current) {
                            Ok(Some(value)) => value,
                            Ok(None) => return Ok(None),
                            Err(error) => return Err(error),
                        };
                    let expert_output = match outcome {
                        SchedulerActionOutcome::Executed { activation, .. } => activation,
                        _ => return Err(RuntimeError::ForwardContract),
                    };
                    if hyper_connection {
                        slots[3] = Some(expert_output);
                        match self.retire_forward_slot(slots, 2, token) {
                            Ok(()) => {}
                            Err(error) => return Err(error),
                        }
                        slots[2] = slots[3].take();
                    } else {
                        slots[1] = Some(expert_output);
                    }
                    index = match routed_index.checked_add(1) {
                        Some(value) => value,
                        None => return Err(RuntimeError::ForwardContract),
                    };
                }
                OperationKind::SparseExperts { .. } | OperationKind::DraftInput => {
                    return Err(RuntimeError::ForwardContract);
                }
                OperationKind::Residual { .. } => {
                    let (left, right) = match (slots[0], slots[1]) {
                        (Some(left), Some(right)) => (left, right),
                        _ => return Err(RuntimeError::ForwardContract),
                    };
                    let actions = match self.next_actions(
                        index,
                        Some(OperationInput::Residual {
                            execution,
                            left,
                            right,
                        }),
                        None,
                    ) {
                        Ok(value) => value,
                        Err(error) => return Err(error),
                    };
                    let mut output = None;
                    for action in actions {
                        match action {
                            SchedulerAction::Execute {
                                operation_index,
                                input,
                            } => {
                                let res = self.execute_residual_measured(
                                    operation_index,
                                    input,
                                    &mut token.summary.execution_nanoseconds,
                                    &mut token.summary.synchronization_nanoseconds,
                                    &mut token.summary.measurement_saturated,
                                );
                                match res {
                                    Ok(SchedulerActionOutcome::Executed { activation, .. }) => {
                                        output = Some(activation);
                                    }
                                    Ok(_) => return Err(RuntimeError::ForwardContract),
                                    Err(error) => return Err(error),
                                }
                            }
                            _ => return Err(RuntimeError::ForwardContract),
                        }
                    }
                    let residual_activation = match output {
                        Some(value) => value,
                        None => return Err(RuntimeError::ForwardContract),
                    };
                    slots[2] = Some(residual_activation);
                    for slot_index in [1, 0] {
                        match self.retire_forward_slot(slots, slot_index, token) {
                            Ok(()) => {}
                            Err(error) => return Err(error),
                        }
                    }
                    slots[0] = slots[2].take();
                    index += 1;
                }
                OperationKind::FinalNormalization => {
                    let current = match slots[0] {
                        Some(value) if slots[1].is_none() => value,
                        _ => return Err(RuntimeError::ForwardContract),
                    };
                    let actions = match self.next_actions(
                        index,
                        Some(OperationInput::Activation {
                            execution,
                            activation: current,
                        }),
                        None,
                    ) {
                        Ok(value) => value,
                        Err(error) => return Err(error),
                    };
                    let mut output = None;
                    for action in actions {
                        match action {
                            SchedulerAction::EnsureHost { .. }
                            | SchedulerAction::EnsureDevice { .. } => {
                                match self.prepare_action_measured(action, token) {
                                    Ok(()) => {}
                                    Err(error) => return Err(error),
                                }
                            }
                            SchedulerAction::Execute {
                                operation_index,
                                input,
                            } => {
                                let res = self.execute_final_normalization_measured(
                                    operation_index,
                                    input,
                                    &mut token.summary.execution_nanoseconds,
                                    &mut token.summary.synchronization_nanoseconds,
                                    &mut token.summary.measurement_saturated,
                                );
                                match res {
                                    Ok(SchedulerActionOutcome::Executed { activation, .. }) => {
                                        output = Some(activation);
                                    }
                                    Ok(_) => return Err(RuntimeError::ForwardContract),
                                    Err(error) => return Err(error),
                                }
                            }
                            _ => return Err(RuntimeError::ForwardContract),
                        }
                    }
                    let norm_activation = match output {
                        Some(value) => value,
                        None => return Err(RuntimeError::ForwardContract),
                    };
                    slots[1] = Some(norm_activation);
                    match self.retire_forward_slot(slots, 0, token) {
                        Ok(()) => {}
                        Err(error) => return Err(error),
                    }
                    slots[0] = slots[1].take();
                    index += 1;
                }
                OperationKind::LanguageModelHead => {
                    return self
                        .run_language_model_head((execution, token), slots, index, operation_count)
                        .map(Some);
                }
            }
        }
        Err(RuntimeError::ForwardContract)
    }
}

/// The input of a stream mix or collapse: the streams in slot 0, with the mix
/// carried in slot 1 if a previous sublayer left one.
fn streams_input(
    execution: ExecutionContext,
    slots: &[Option<ActivationId>; 4],
) -> Result<OperationInput, RuntimeError> {
    match (slots[0], slots[1], slots[2], slots[3]) {
        (Some(activation), None, None, None) => Ok(OperationInput::Activation {
            execution,
            activation,
        }),
        (Some(streams), Some(coefficients), None, None) => {
            Ok(OperationInput::StreamsWithCarriedMix {
                execution,
                streams,
                coefficients,
            })
        }
        _ => Err(RuntimeError::ForwardContract),
    }
}

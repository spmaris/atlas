use super::*;

impl<B> Runtime<B>
where
    B: ModelBackend,
{
    /// Walks the plan. With `prefill` the walk ends right after the plan's
    /// last attention operation, the only one whose effects later positions
    /// read: every live slot is retired and the result is `Ok(None)`. A plan
    /// without an attention operation, and every non-prefill walk, runs to the
    /// logits and returns `Ok(Some((logits, selected token)))`.
    pub(super) fn run_forward_plan(
        &mut self,
        execution: ExecutionContext,
        token: &mut TokenExecution,
        slots: &mut [Option<ActivationId>; 4],
        caches: Option<&[LayerCaches]>,
        prefill: bool,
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
        let mut index = 0_usize;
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
                OperationKind::TokenMix { .. } | OperationKind::NgramEmbedding { .. } => {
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
                    let streams = match (slots[0], slots[1], slots[2], slots[3]) {
                        (Some(value), None, None, None) => value,
                        _ => return Err(RuntimeError::ForwardContract),
                    };
                    let outcome = match self.run_stream_operation(
                        index,
                        OperationInput::Activation {
                            execution,
                            activation: streams,
                        },
                        token,
                    ) {
                        Ok(value) => value,
                        Err(error) => return Err(error),
                    };
                    match outcome {
                        SchedulerActionOutcome::StreamMixed {
                            mixed,
                            coefficients,
                            ..
                        } => {
                            slots[1] = Some(coefficients);
                            slots[2] = Some(mixed);
                        }
                        _ => return Err(RuntimeError::ForwardContract),
                    }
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
                    for slot_index in [2, 1, 0] {
                        match self.retire_forward_slot(slots, slot_index, token) {
                            Ok(()) => {}
                            Err(error) => return Err(error),
                        }
                    }
                    slots[0] = slots[3].take();
                    index += 1;
                }
                OperationKind::StreamCollapse => {
                    let streams = match (slots[0], slots[1], slots[2], slots[3]) {
                        (Some(value), None, None, None) => value,
                        _ => return Err(RuntimeError::ForwardContract),
                    };
                    let outcome = match self.run_stream_operation(
                        index,
                        OperationInput::Activation {
                            execution,
                            activation: streams,
                        },
                        token,
                    ) {
                        Ok(value) => value,
                        Err(error) => return Err(error),
                    };
                    match outcome {
                        SchedulerActionOutcome::Executed { activation, .. } => {
                            slots[1] = Some(activation);
                        }
                        _ => return Err(RuntimeError::ForwardContract),
                    }
                    match self.retire_forward_slot(slots, 0, token) {
                        Ok(()) => {}
                        Err(error) => return Err(error),
                    }
                    slots[0] = slots[1].take();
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
                    let (_, outcome) =
                        match token.route_and_execute(self, index, routed_index, current) {
                            Ok(value) => value,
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
                    if index + 1 != operation_count {
                        return Err(RuntimeError::ForwardContract);
                    }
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
                    let mut vocabulary = 0_u64;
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
                                let res = self.execute_linear_scheduler_action_measured(
                                    action,
                                    &mut measurements,
                                );
                                token.record_execution(measurements);
                                match res {
                                    Ok(SchedulerActionOutcome::Executed {
                                        activation,
                                        shape,
                                        ..
                                    }) => {
                                        vocabulary = shape[1];
                                        output = Some(activation);
                                    }
                                    Ok(_) => return Err(RuntimeError::ForwardContract),
                                    Err(error) => return Err(error),
                                }
                            }
                            _ => return Err(RuntimeError::ForwardContract),
                        }
                    }
                    let logits_activation = match output {
                        Some(value) => value,
                        None => return Err(RuntimeError::ForwardContract),
                    };
                    slots[1] = Some(logits_activation);
                    match self.retire_forward_slot(slots, 0, token) {
                        Ok(()) => {}
                        Err(error) => return Err(error),
                    }
                    slots[0] = slots[1].take();
                    let selected_token = match self.read_and_select_logits(
                        index,
                        logits_activation,
                        vocabulary,
                        token,
                    ) {
                        Ok(value) => value,
                        Err(error) => return Err(error),
                    };
                    slots[0] = None;
                    return Ok(Some((logits_activation, selected_token)));
                }
            }
        }
        Err(RuntimeError::ForwardContract)
    }
}

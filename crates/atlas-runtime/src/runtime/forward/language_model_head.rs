use super::*;

impl<B> Runtime<B>
where
    B: ModelBackend,
{
    /// The language-model head, the last plan operation: logits from the one
    /// live slot, then the selected token. Leaves every slot empty.
    pub(super) fn run_language_model_head(
        &mut self,
        (execution, token): (ExecutionContext, &mut TokenExecution),
        slots: &mut [Option<ActivationId>; 4],
        index: usize,
        operation_count: usize,
    ) -> Result<(ActivationId, TokenId), RuntimeError> {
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
                SchedulerAction::EnsureHost { .. } | SchedulerAction::EnsureDevice { .. } => {
                    match self.prepare_action_measured(action, token) {
                        Ok(()) => {}
                        Err(error) => return Err(error),
                    }
                }
                SchedulerAction::Execute { .. } => {
                    let mut measurements = self.numerical_measurements(index);
                    let res =
                        self.execute_linear_scheduler_action_measured(action, &mut measurements);
                    token.record_execution(measurements);
                    match res {
                        Ok(SchedulerActionOutcome::Executed {
                            activation, shape, ..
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
        let selected_token =
            match self.read_and_select_logits(index, logits_activation, vocabulary, token) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
        slots[0] = None;
        Ok((logits_activation, selected_token))
    }
}

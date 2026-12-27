use super::*;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SchedulerActionOutcome {
    HostLoaded {
        group: WeightGroupId,
        bytes: u64,
    },
    HostCacheHit {
        group: WeightGroupId,
        bytes: u64,
    },
    DeviceLoaded {
        group: WeightGroupId,
        bytes: u64,
    },
    DeviceCacheHit {
        group: WeightGroupId,
        bytes: u64,
    },
    Executed {
        operation_index: usize,
        activation: ActivationId,
        logical_dtype: StoredDType,
        shape: [u64; 2],
        byte_len: u64,
    },
    /// `StreamMix` publishes two activations: the site-normalized mixed row
    /// `[1, hidden]` and the coefficients `[1, streams + streams^2]`.
    StreamMixed {
        operation_index: usize,
        mixed: ActivationId,
        coefficients: ActivationId,
        hidden: u64,
        coefficient_features: u64,
    },
}

impl<B: DeviceMemoryBackend> Runtime<B> {
    pub fn next_actions(
        &self,
        operation_index: usize,
        input: Option<OperationInput>,
        routing: Option<&RoutingDecision>,
    ) -> Result<Vec<SchedulerAction>, RuntimeError> {
        // Sequence-state attention exists only at position 0,
        // except for a latent layer that is given the caches of its rows.
        // Refuse before any weight group is scheduled for staging.
        if let (Some(input), Some(operation)) = (input, self.plan.operations().get(operation_index))
        {
            let position = input.execution().token_position().value();
            let needs_state = match (operation.kind(), operation.attention()) {
                (
                    OperationKind::Attention { .. },
                    Some(atlas_core::AttentionPlan::LatentSink(latent)),
                ) if (latent.is_window_only()
                    && matches!(input, OperationInput::ActivationWithKvCache { .. }))
                    || ((latent.compressor_only().is_some()
                        || latent.indexed_compressor().is_some())
                        && matches!(input, OperationInput::ActivationWithKvCaches { .. }))
                    || matches!(input, OperationInput::ActivationWithSharedRows { .. }) =>
                {
                    false
                }
                (OperationKind::Attention { .. }, Some(attention)) => {
                    attention.requires_sequence_state()
                }
                _ => false,
            };
            if needs_state && position > 0 {
                return Err(RuntimeError::PositionRequiresSequenceState {
                    operation: operation_index,
                    position,
                });
            }
        }
        match Scheduler::next_actions(
            &self.plan,
            operation_index,
            &self.weights.residency,
            input,
            routing,
        ) {
            Ok(value) => Ok(self.embedding.retain_loaded(value)),
            Err(source) => Err(RuntimeError::Scheduler(source)),
        }
    }

    pub fn execute_scheduler_action(
        &mut self,
        action: SchedulerAction,
    ) -> Result<SchedulerActionOutcome, RuntimeError> {
        match action {
            SchedulerAction::PrepareSelectedGroup {
                operation_index, ..
            } => Err(RuntimeError::SelectedWeightResolutionRequired {
                operation: operation_index,
            }),
            SchedulerAction::ExecuteRouted {
                operation_index, ..
            } => Err(RuntimeError::RoutedExecutionBackendRequired {
                operation: operation_index,
            }),
            SchedulerAction::EnsureHost {
                group,
                operation_index,
                execution,
            } => self.ensure_weight_group(
                Tier::Host,
                group,
                operation_index,
                execution,
                &mut crate::PreparationMeasurements::default(),
            ),
            SchedulerAction::EnsureDevice {
                group,
                operation_index,
                execution,
            } => self.ensure_weight_group(
                Tier::Device,
                group,
                operation_index,
                execution,
                &mut crate::PreparationMeasurements::default(),
            ),
            SchedulerAction::Execute {
                operation_index, ..
            } => match self
                .plan
                .operations()
                .get(operation_index)
                .map(|operation| operation.kind())
            {
                Some(OperationKind::LanguageModelHead) => {
                    Err(RuntimeError::LinearExecutionBackendRequired {
                        operation: operation_index,
                    })
                }
                Some(OperationKind::Routing { .. }) => {
                    Err(RuntimeError::RoutingExecutionBackendRequired {
                        operation: operation_index,
                    })
                }
                Some(OperationKind::Attention { .. }) => {
                    Err(RuntimeError::AttentionExecutionBackendRequired {
                        operation: operation_index,
                    })
                }
                Some(OperationKind::Residual { .. }) => {
                    Err(RuntimeError::ResidualExecutionBackendRequired {
                        operation: operation_index,
                    })
                }
                Some(OperationKind::FinalNormalization) => {
                    Err(RuntimeError::NormalizationExecutionBackendRequired {
                        operation: operation_index,
                    })
                }
                Some(
                    OperationKind::StreamMix { .. }
                    | OperationKind::StreamCombine { .. }
                    | OperationKind::StreamCollapse,
                ) => Err(RuntimeError::StreamExecutionBackendRequired {
                    operation: operation_index,
                }),
                _ => Err(RuntimeError::EmbeddingExecutionBackendRequired {
                    operation: operation_index,
                }),
            },
        }
    }
}

impl<B: EmbeddingExecutionBackend> Runtime<B> {
    pub fn execute_embedding_scheduler_action(
        &mut self,
        action: SchedulerAction,
    ) -> Result<SchedulerActionOutcome, RuntimeError> {
        self.execute_embedding_scheduler_action_measured(
            action,
            &mut crate::observability::ExecutionMeasurements::default(),
        )
    }

    pub(super) fn execute_embedding_scheduler_action_measured(
        &mut self,
        action: SchedulerAction,
        measurements: &mut crate::observability::ExecutionMeasurements,
    ) -> Result<SchedulerActionOutcome, RuntimeError> {
        match action {
            action @ (SchedulerAction::EnsureHost { .. }
            | SchedulerAction::EnsureDevice { .. }
            | SchedulerAction::PrepareSelectedGroup { .. }
            | SchedulerAction::ExecuteRouted { .. }) => self.execute_scheduler_action(action),
            SchedulerAction::Execute {
                operation_index,
                input,
            } => self.execute_operation(operation_index, input, measurements),
        }
    }
}

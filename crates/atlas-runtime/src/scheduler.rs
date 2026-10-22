use std::collections::BTreeSet;

use atlas_core::{ActivationId, ExecutionContext, ModelPlan, OperationKind, WeightGroupId};

use crate::{ResidencyManager, ResidencyTier, SchedulerError, TierState};

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SchedulerAction {
    EnsureHost {
        group: WeightGroupId,
        operation_index: usize,
        execution: ExecutionContext,
    },
    EnsureDevice {
        group: WeightGroupId,
        operation_index: usize,
        execution: ExecutionContext,
    },
    Execute {
        operation_index: usize,
        input: OperationInput,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OperationInput {
    Token {
        execution: ExecutionContext,
    },
    Activation {
        execution: ExecutionContext,
        activation: ActivationId,
    },
}

impl OperationInput {
    #[must_use]
    pub const fn execution(self) -> ExecutionContext {
        match self {
            Self::Token { execution } | Self::Activation { execution, .. } => execution,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RoutingDecision {
    selected_groups: Vec<WeightGroupId>,
}

impl RoutingDecision {
    #[must_use]
    pub const fn new(selected_groups: Vec<WeightGroupId>) -> Self {
        Self { selected_groups }
    }

    #[must_use]
    pub fn selected_groups(&self) -> impl ExactSizeIterator<Item = WeightGroupId> + '_ {
        self.selected_groups.iter().copied()
    }
}

pub struct Scheduler;

impl Scheduler {
    pub fn next_actions(
        plan: &ModelPlan,
        operation_index: usize,
        residency: &ResidencyManager,
        input: Option<OperationInput>,
        routing: Option<&RoutingDecision>,
    ) -> Result<Vec<SchedulerAction>, SchedulerError> {
        let operation = match plan.operations().get(operation_index) {
            Some(value) => value,
            None => return Err(SchedulerError::UnknownOperation { operation_index }),
        };
        let mut groups: Vec<WeightGroupId> = operation.required_weight_groups().collect();
        match (operation.routed_weight_groups(), routing) {
            (Some(_), None) => {
                return Err(SchedulerError::MissingRoutingDecision {
                    operation: operation_index,
                });
            }
            (None, Some(_)) => {
                return Err(SchedulerError::UnexpectedRoutingDecision {
                    operation: operation_index,
                });
            }
            (Some(candidates), Some(decision)) => {
                let selected: Vec<WeightGroupId> = decision.selected_groups().collect();
                if selected.len() > candidates.max_active() {
                    return Err(SchedulerError::TooManyRoutedGroups {
                        operation: operation_index,
                        selected: selected.len(),
                        max_active: candidates.max_active(),
                    });
                }
                let candidate_set: BTreeSet<WeightGroupId> = candidates.candidates().collect();
                let mut selected_set = BTreeSet::new();
                for group in selected {
                    if !candidate_set.contains(&group) {
                        return Err(SchedulerError::GroupNotRoutedCandidate {
                            operation: operation_index,
                            group,
                        });
                    }
                    if !selected_set.insert(group) {
                        return Err(SchedulerError::DuplicateRoutedGroup {
                            operation: operation_index,
                            group,
                        });
                    }
                }
                for candidate in candidates.candidates() {
                    if selected_set.contains(&candidate) {
                        groups.push(candidate);
                    }
                }
            }
            (None, None) => {}
        }

        let input = match input {
            Some(value) => value,
            None => {
                return Err(SchedulerError::MissingOperationInput {
                    operation: operation_index,
                });
            }
        };
        match (operation.kind(), input) {
            (OperationKind::Embedding, OperationInput::Token { .. }) => {}
            (OperationKind::LanguageModelHead, OperationInput::Activation { .. }) => {}
            (OperationKind::Attention { .. }, OperationInput::Activation { .. }) => {}
            (kind, provided) => {
                return Err(SchedulerError::InappropriateOperationInput {
                    operation: operation_index,
                    kind: kind.clone(),
                    input: provided,
                });
            }
        }

        let mut actions = Vec::new();
        for group in groups {
            let state = match residency.state(group) {
                Some(value) => value,
                None => {
                    return Err(SchedulerError::UnknownWeightGroup {
                        operation: operation_index,
                        group,
                    });
                }
            };
            match append_residency_actions(
                operation_index,
                input.execution(),
                group,
                state.host(),
                state.device(),
                &mut actions,
            ) {
                Ok(()) => {}
                Err(error) => return Err(error),
            }
        }
        actions.push(SchedulerAction::Execute {
            operation_index,
            input,
        });
        Ok(actions)
    }
}

fn append_residency_actions(
    operation: usize,
    execution: ExecutionContext,
    group: WeightGroupId,
    host: TierState,
    device: TierState,
    actions: &mut Vec<SchedulerAction>,
) -> Result<(), SchedulerError> {
    match host {
        TierState::Absent => actions.push(SchedulerAction::EnsureHost {
            group,
            operation_index: operation,
            execution,
        }),
        TierState::Resident => {}
        TierState::Loading | TierState::Evicting | TierState::Failed(_) => {
            return Err(SchedulerError::TierNotReady {
                operation,
                group,
                tier: ResidencyTier::Host,
                state: host,
            });
        }
    }
    match device {
        TierState::Absent => actions.push(SchedulerAction::EnsureDevice {
            group,
            operation_index: operation,
            execution,
        }),
        TierState::Resident => {}
        TierState::Loading | TierState::Evicting | TierState::Failed(_) => {
            return Err(SchedulerError::TierNotReady {
                operation,
                group,
                tier: ResidencyTier::Device,
                state: device,
            });
        }
    }
    Ok(())
}

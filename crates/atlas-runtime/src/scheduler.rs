use std::collections::BTreeSet;

use atlas_core::{
    ActivationId, ExecutionContext, KvCacheId, ModelPlan, OperationKind, WeightGroupId,
};

use crate::WeightSource;
use crate::{ResidencyManager, ResidencyTier, SchedulerError, TierState};
use atlas_core::{ExpertSelection, RoutingDecision};
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SelectedWeightWork {
    ValidateDeviceResident,
    TransferHostToDevice,
    LoadAndTransfer,
}
impl SelectedWeightWork {
    pub(crate) const fn initial_source(self) -> WeightSource {
        match self {
            Self::ValidateDeviceResident => WeightSource::DeviceResidentHit,
            Self::TransferHostToDevice => WeightSource::HostResidentHit,
            Self::LoadAndTransfer => WeightSource::StorageLoad,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum SchedulerAction {
    PrepareSelectedGroup {
        operation_index: usize,
        execution: ExecutionContext,
        layer: u32,
        selection: ExpertSelection,
        initial_source: WeightSource,
        work: SelectedWeightWork,
    },
    ExecuteRouted {
        operation_index: usize,
        input: OperationInput,
        decision: RoutingDecision,
    },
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
    ActivationWithKvCache {
        execution: ExecutionContext,
        activation: ActivationId,
        kv_cache: KvCacheId,
    },
    ActivationWithKvCaches {
        execution: ExecutionContext,
        activation: ActivationId,
        window: KvCacheId,
        main: CompressorCaches,
        indexer: Option<CompressorCaches>,
    },
    /// A layer whose compressed rows or selection may belong to another layer.
    ActivationWithSharedRows {
        execution: ExecutionContext,
        activation: ActivationId,
        window: KvCacheId,
        rows: SharedRowCaches,
    },
    Residual {
        execution: ExecutionContext,
        left: ActivationId,
        right: ActivationId,
    },
    /// The streams with the coefficients of the previous sublayer, whose `pre`
    /// entries mix them: a delayed stream mix or a carried collapse.
    StreamsWithCarriedMix {
        execution: ExecutionContext,
        streams: ActivationId,
        coefficients: ActivationId,
    },
    StreamCombine {
        execution: ExecutionContext,
        streams: ActivationId,
        coefficients: ActivationId,
        sublayer: ActivationId,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CompressorCaches {
    pub pre_pool: KvCacheId,
    pub compressed: Option<KvCacheId>,
}

/// The caches of one layer's compressed rows, for the layer that makes them and
/// for those that read them. `rows` and `index_keys` hold one row per complete
/// group of tokens; `members`, for the owner of a pooling compressor only, one
/// per token.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SharedRowCaches {
    pub members: Option<KvCacheId>,
    pub rows: Option<KvCacheId>,
    pub index_keys: Option<KvCacheId>,
}

impl OperationInput {
    #[must_use]
    pub const fn execution(self) -> ExecutionContext {
        match self {
            Self::Token { execution }
            | Self::Activation { execution, .. }
            | Self::ActivationWithKvCache { execution, .. }
            | Self::ActivationWithKvCaches { execution, .. }
            | Self::ActivationWithSharedRows { execution, .. }
            | Self::Residual { execution, .. }
            | Self::StreamsWithCarriedMix { execution, .. }
            | Self::StreamCombine { execution, .. } => execution,
        }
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
                let metadata = match operation.kind() {
                    OperationKind::SparseExperts { layer } => plan
                        .operations()
                        .iter()
                        .find(|o| o.kind() == &OperationKind::Routing { layer: *layer })
                        .and_then(|o| o.routing()),
                    _ => None,
                };
                let (normalization, top_k) = match metadata {
                    Some(atlas_core::RoutingPlan::Dense(p)) => (p.normalization(), Some(p.top_k())),
                    _ => (atlas_core::RoutingNormalization::None, None),
                };
                let order: Vec<_> = candidates.candidates().collect();
                let validation = match (metadata, operation.expert_execution()) {
                    (Some(atlas_core::RoutingPlan::Dense(_)), _) => {
                        decision.validate_selected(&order, normalization, top_k)
                    }
                    // Scored and hashed routing carry their own evidence contract:
                    // keys descend only for scored routing, and a hash table fixes
                    // the ids without any score order.
                    (Some(atlas_core::RoutingPlan::Scored(p)), _) => {
                        decision.validate_scored(&order, p)
                    }
                    (Some(atlas_core::RoutingPlan::Hashed(p)), _) => {
                        decision.validate_hashed(&order, p)
                    }
                    (_, Some(p)) => decision.validate_expert_evidence(&order, p.weight_source()),
                    _ => decision.validate_selected(&order, normalization, top_k),
                };
                match validation {
                    Ok(()) => {}
                    Err(source) => {
                        return Err(SchedulerError::InvalidRoutingEvidence {
                            operation: operation_index,
                            source,
                        });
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
            (
                OperationKind::Attention { .. },
                OperationInput::Activation { .. }
                | OperationInput::ActivationWithKvCache { .. }
                | OperationInput::ActivationWithKvCaches { .. }
                | OperationInput::ActivationWithSharedRows { .. },
            ) => {}
            (
                OperationKind::Routing { .. } | OperationKind::SparseExperts { .. },
                OperationInput::Activation { .. },
            ) => {}
            (OperationKind::Residual { .. }, OperationInput::Residual { .. }) => {}
            (OperationKind::FinalNormalization, OperationInput::Activation { .. }) => {}
            (
                OperationKind::StreamMix { .. } | OperationKind::StreamCollapse,
                OperationInput::Activation { .. } | OperationInput::StreamsWithCarriedMix { .. },
            ) => {}
            (OperationKind::NgramEmbedding { .. }, OperationInput::Activation { .. }) => {}
            (OperationKind::StreamCombine { .. }, OperationInput::StreamCombine { .. }) => {}
            (kind, provided) => {
                return Err(SchedulerError::InappropriateOperationInput {
                    operation: operation_index,
                    kind: kind.clone(),
                    input: provided,
                });
            }
        }

        let mut actions = match required_group_actions(
            operation,
            operation_index,
            input.execution(),
            residency,
        ) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        if let (OperationKind::SparseExperts { layer }, Some(decision)) =
            (operation.kind(), routing)
        {
            for selection in decision.selections() {
                let group = selection.group();
                let state = match residency.state(group) {
                    Some(v) => v,
                    None => {
                        return Err(SchedulerError::UnknownWeightGroup {
                            operation: operation_index,
                            group,
                        });
                    }
                };
                let work =
                    match work_from_tiers(operation_index, group, state.host(), state.device()) {
                        Ok(v) => v,
                        Err(e) => return Err(e),
                    };
                actions.push(SchedulerAction::PrepareSelectedGroup {
                    operation_index,
                    execution: input.execution(),
                    layer: *layer,
                    selection,
                    initial_source: work.initial_source(),
                    work,
                });
            }
            actions.push(SchedulerAction::ExecuteRouted {
                operation_index,
                input,
                decision: decision.clone(),
            });
        } else {
            actions.push(SchedulerAction::Execute {
                operation_index,
                input,
            });
        }
        Ok(actions)
    }
}

pub(crate) fn required_group_actions(
    operation: &atlas_core::Operation,
    operation_index: usize,
    execution: ExecutionContext,
    residency: &ResidencyManager,
) -> Result<Vec<SchedulerAction>, SchedulerError> {
    // A scored router with a selection bias, and a hashed router, read that
    // data from the host store, so the host copy is required even while the
    // device copy is resident.
    let host_required = matches!(operation.kind(), OperationKind::Routing { .. })
        && operation.routing().is_some_and(router_reads_host_data);
    let mut actions = Vec::new();
    for group in operation.required_weight_groups() {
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
            execution,
            group,
            state.host(),
            state.device(),
            host_required,
            &mut actions,
        ) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
    }
    Ok(actions)
}

pub(crate) fn router_reads_host_data(routing: &atlas_core::RoutingPlan) -> bool {
    match routing {
        atlas_core::RoutingPlan::Scored(p) => p.selection_bias(),
        atlas_core::RoutingPlan::Hashed(_) => true,
        atlas_core::RoutingPlan::Dense(_) | atlas_core::RoutingPlan::Unsupported => false,
    }
}

fn append_residency_actions(
    operation: usize,
    execution: ExecutionContext,
    group: WeightGroupId,
    host: TierState,
    device: TierState,
    host_required: bool,
    actions: &mut Vec<SchedulerAction>,
) -> Result<(), SchedulerError> {
    if device == TierState::Resident && !host_required {
        return Ok(());
    }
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

pub(crate) fn work_from_tiers(
    operation: usize,
    group: WeightGroupId,
    host: TierState,
    device: TierState,
) -> Result<SelectedWeightWork, SchedulerError> {
    match device {
        TierState::Resident => return Ok(SelectedWeightWork::ValidateDeviceResident),
        TierState::Absent => {}
        state => {
            return Err(SchedulerError::TierNotReady {
                operation,
                group,
                tier: ResidencyTier::Device,
                state,
            });
        }
    }
    match host {
        TierState::Resident => Ok(SelectedWeightWork::TransferHostToDevice),
        TierState::Absent => Ok(SelectedWeightWork::LoadAndTransfer),
        state => Err(SchedulerError::TierNotReady {
            operation,
            group,
            tier: ResidencyTier::Host,
            state,
        }),
    }
}

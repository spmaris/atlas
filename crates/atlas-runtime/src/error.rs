use atlas_core::{StoredDType, TensorId, WeightGroupId};
use thiserror::Error;

use crate::{ResidencyState, ResidencyTier, ResidencyTransition, TierState};

#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum ResidencyError {
    #[error("unknown weight group {group:?}")]
    UnknownGroup { group: WeightGroupId },
    #[error("transition {transition:?} is illegal from {state:?} for {group:?}")]
    IllegalTransition {
        group: WeightGroupId,
        state: ResidencyState,
        transition: ResidencyTransition,
    },
}

#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum SchedulerError {
    #[error("operation index {operation_index} does not exist")]
    UnknownOperation { operation_index: usize },
    #[error("operation {operation} references unknown residency group {group:?}")]
    UnknownWeightGroup {
        operation: usize,
        group: WeightGroupId,
    },
    #[error("operation {operation} requires an explicit routing decision")]
    MissingRoutingDecision { operation: usize },
    #[error("operation {operation} does not accept a routing decision")]
    UnexpectedRoutingDecision { operation: usize },
    #[error("operation {operation} selected {selected} routed groups, exceeding {max_active}")]
    TooManyRoutedGroups {
        operation: usize,
        selected: usize,
        max_active: usize,
    },
    #[error("weight group {group:?} is not a routed candidate for operation {operation}")]
    GroupNotRoutedCandidate {
        operation: usize,
        group: WeightGroupId,
    },
    #[error("weight group {group:?} is repeated in routing decision for operation {operation}")]
    DuplicateRoutedGroup {
        operation: usize,
        group: WeightGroupId,
    },
    #[error("operation {operation} cannot prepare {group:?}: {tier:?} tier is {state:?}")]
    TierNotReady {
        operation: usize,
        group: WeightGroupId,
        tier: ResidencyTier,
        state: TierState,
    },
}

#[derive(Debug, Error)]
pub enum RuntimeError {
    #[error("plan tensor {tensor:?} named {name} does not resolve in checkpoint index")]
    UnresolvedTensor { tensor: TensorId, name: String },
    #[error(
        "plan tensor {tensor:?} dtype {plan_dtype:?} does not match checkpoint dtype {checkpoint_dtype:?}"
    )]
    TensorDTypeMismatch {
        tensor: TensorId,
        plan_dtype: StoredDType,
        checkpoint_dtype: StoredDType,
    },
    #[error("plan tensor {tensor:?} shape does not match checkpoint shape")]
    TensorShapeMismatch {
        tensor: TensorId,
        plan_shape: Vec<u64>,
        checkpoint_shape: Vec<u64>,
    },
    #[error("schedule action construction failed")]
    Scheduler(#[source] SchedulerError),
    #[error("residency transition failed")]
    Residency(#[source] ResidencyError),
}

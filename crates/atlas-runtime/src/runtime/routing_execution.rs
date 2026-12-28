use super::*;
use crate::{
    CleanupStatus, PreparationMeasurements, ResolutionResult, RoutingMeasurements,
    WeightResolution, WeightResolutionOutcome,
};
use atlas_backend::{LinearExecutionBackend, RouterScoreReadbackBackend};
use atlas_core::{
    ExecutionContext, ExpertSelection, RoutingDecision, RoutingPlan, StoredDType, TensorRole,
    WeightGroupId,
};
mod router_action;
mod selected_weights;
mod token_routing;
pub(in crate::runtime) use token_routing::RoutingScope;
pub(crate) use token_routing::RoutingStage;

enum SelectionData {
    None,
    Bias(Vec<f32>),
    Row(Vec<i64>),
}
#[derive(Debug)]
pub enum RouterActionOutcome {
    Prepared(SchedulerActionOutcome),
    Routed(RoutingDecision),
}
fn executable_routing(routing: Option<&RoutingPlan>) -> bool {
    matches!(
        routing,
        Some(RoutingPlan::Dense(_) | RoutingPlan::Scored(_) | RoutingPlan::Hashed(_))
    )
}
fn cleanup_failed(error: &RuntimeError) -> bool {
    matches!(
        error,
        RuntimeError::DeviceCleanup { .. }
            | RuntimeError::DeviceRelease { .. }
            | RuntimeError::ActivationCleanup { .. }
            | RuntimeError::ActivationRelease { .. }
            | RuntimeError::RoutingCleanup { .. }
    )
}
#[cfg(test)]
mod tests;

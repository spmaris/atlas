use super::*;

/// Operations only the Qwen4 forward pass (`run_qwen4_token`) executes.
pub(super) fn operation_is_qwen4_kind(operation: &atlas_core::Operation) -> bool {
    matches!(
        operation.kind(),
        OperationKind::TokenMix { .. } | OperationKind::NgramEmbedding { .. }
    ) || matches!(operation.attention(), Some(AttentionPlan::Grouped(_)))
        || operation.low_rank_hyper_connection().is_some()
        || operation
            .expert_execution()
            .is_some_and(|expert| expert.has_fused_gate_up() || expert.has_gated_shared_expert())
}

/// Whether generation drives the plan through the Qwen4 forward pass.
pub(super) fn plan_is_qwen4_kind(plan: &atlas_core::ModelPlan) -> bool {
    plan.operations().iter().any(operation_is_qwen4_kind)
}

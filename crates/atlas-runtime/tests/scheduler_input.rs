use atlas_core::{
    ModelPlan, Operation, OperationKind, StoredDType, TensorId, TensorRole, TensorSpec, TokenId,
    WeightGroup, WeightGroupId, WeightGroupKind, WeightGroupMember,
};
use atlas_runtime::{OperationInput, ResidencyManager, Scheduler, SchedulerAction, SchedulerError};

fn require_ok<T, E: std::fmt::Debug>(result: Result<T, E>) -> T {
    match result {
        Ok(value) => value,
        Err(error) => panic!("unexpected error: {error:?}"),
    }
}

fn embedding_plan() -> (ModelPlan, WeightGroupId) {
    let tensor = TensorId::new(11);
    let group = WeightGroupId::new(12);
    let plan = require_ok(ModelPlan::new(
        "scheduler-input",
        vec![TensorSpec::new(
            tensor,
            "embedding.weight",
            vec![4, 2],
            StoredDType::F32,
            None,
        )],
        vec![WeightGroup::new(
            group,
            WeightGroupKind::Embedding,
            vec![WeightGroupMember::new(tensor, TensorRole::Weight)],
        )],
        vec![Operation::new(OperationKind::Embedding, vec![group])],
    ));
    (plan, group)
}

#[test]
fn scheduler_retains_exact_token_in_self_contained_execute_action() {
    let (plan, group) = embedding_plan();
    let residency = ResidencyManager::new([group]);
    let input = OperationInput::Token {
        execution: atlas_core::ExecutionContext::new(
            atlas_core::ExecutionTraceId::new(1),
            TokenId::new(3),
            atlas_core::TokenPosition::new(0),
        ),
    };

    let actions = require_ok(Scheduler::next_actions(
        &plan,
        0,
        &residency,
        Some(input),
        None,
    ));

    assert_eq!(
        actions,
        vec![
            SchedulerAction::EnsureHost {
                group,
                operation_index: 0,
                execution: atlas_core::ExecutionContext::new(
                    atlas_core::ExecutionTraceId::new(1),
                    atlas_core::TokenId::new(3),
                    atlas_core::TokenPosition::new(0)
                )
            },
            SchedulerAction::EnsureDevice {
                group,
                operation_index: 0,
                execution: atlas_core::ExecutionContext::new(
                    atlas_core::ExecutionTraceId::new(1),
                    atlas_core::TokenId::new(3),
                    atlas_core::TokenPosition::new(0)
                )
            },
            SchedulerAction::Execute {
                operation_index: 0,
                input,
            },
        ]
    );
}

#[test]
fn scheduler_rejects_missing_input_before_preparing_residency() {
    let (plan, group) = embedding_plan();
    let residency = ResidencyManager::new([group]);

    assert!(matches!(
        Scheduler::next_actions(&plan, 0, &residency, None, None),
        Err(SchedulerError::MissingOperationInput { operation: 0 })
    ));
}

#[test]
fn scheduler_rejects_token_input_for_non_embedding_operation() {
    let tensor = TensorId::new(21);
    let group = WeightGroupId::new(22);
    let plan = require_ok(ModelPlan::new(
        "scheduler-inappropriate-input",
        vec![TensorSpec::new(
            tensor,
            "attention.weight",
            vec![1],
            StoredDType::F32,
            None,
        )],
        vec![WeightGroup::new(
            group,
            WeightGroupKind::Attention { layer: 0 },
            vec![WeightGroupMember::new(tensor, TensorRole::Weight)],
        )],
        vec![Operation::new(
            OperationKind::Attention { layer: 0 },
            vec![group],
        )],
    ));
    let residency = ResidencyManager::new([group]);

    assert!(matches!(
        Scheduler::next_actions(
            &plan,
            0,
            &residency,
            Some(OperationInput::Token {
                execution: atlas_core::ExecutionContext::new(
                    atlas_core::ExecutionTraceId::new(1),
                    TokenId::new(0),
                    atlas_core::TokenPosition::new(0)
                )
            }),
            None,
        ),
        Err(SchedulerError::InappropriateOperationInput { operation: 0, .. })
    ));
}

#[test]
fn scheduler_rejects_unknown_operation_before_input_validation() {
    let (plan, group) = embedding_plan();
    let residency = ResidencyManager::new([group]);

    assert!(matches!(
        Scheduler::next_actions(&plan, 9, &residency, None, None),
        Err(SchedulerError::UnknownOperation { operation_index: 9 })
    ));
}

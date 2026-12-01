use atlas_core::{
    ModelPlan, Operation, OperationKind, StoredDType, TensorId, TensorRole, TensorSpec, TokenId,
    WeightGroup, WeightGroupId, WeightGroupKind, WeightGroupMember,
};
use atlas_runtime::{OperationInput, ResidencyManager, Scheduler, SchedulerAction, SchedulerError};

use atlas_testkit::ok as require_ok;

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

#[test]
fn kv_cache_input_is_accepted_for_attention_and_refused_for_embedding() {
    let execution = atlas_core::ExecutionContext::new(
        atlas_core::ExecutionTraceId::new(1),
        TokenId::new(0),
        atlas_core::TokenPosition::new(0),
    );
    let input = OperationInput::ActivationWithKvCache {
        execution,
        activation: atlas_core::ActivationId::new(1),
        kv_cache: atlas_core::KvCacheId::new(1),
    };
    assert_eq!(input.execution(), execution);
    let (plan, group) = embedding_plan();
    assert!(matches!(
        Scheduler::next_actions(&plan, 0, &ResidencyManager::new([group]), Some(input), None),
        Err(SchedulerError::InappropriateOperationInput { operation: 0, .. })
    ));
    let tensor = TensorId::new(31);
    let attention_group = WeightGroupId::new(32);
    let attention = require_ok(ModelPlan::new(
        "scheduler-kv-input",
        vec![TensorSpec::new(
            tensor,
            "attention.weight",
            vec![1],
            StoredDType::F32,
            None,
        )],
        vec![WeightGroup::new(
            attention_group,
            WeightGroupKind::Attention { layer: 0 },
            vec![WeightGroupMember::new(tensor, TensorRole::Weight)],
        )],
        vec![Operation::new(
            OperationKind::Attention { layer: 0 },
            vec![attention_group],
        )],
    ));
    let actions = require_ok(Scheduler::next_actions(
        &attention,
        0,
        &ResidencyManager::new([attention_group]),
        Some(input),
        None,
    ));
    assert!(
        actions
            .iter()
            .any(|a| matches!(a, SchedulerAction::Execute { input: found, .. } if *found == input))
    );
}

use atlas_core::{
    ActivationId, ExecutionContext, ExecutionTraceId, ModelPlan, Operation, OperationKind, TokenId,
    TokenPosition,
};
use atlas_runtime::{OperationInput, ResidencyManager, Scheduler, SchedulerAction};

#[test]
fn preparation_actions_carry_the_callers_trace_position_and_operation() {
    use atlas_core::{
        StoredDType, TensorId, TensorRole, TensorSpec, WeightGroup, WeightGroupId, WeightGroupKind,
        WeightGroupMember,
    };
    let group = WeightGroupId::new(8);
    let tensor = TensorId::new(9);
    let plan = match ModelPlan::new(
        "head",
        vec![TensorSpec::new(
            tensor,
            "head",
            vec![2, 3],
            StoredDType::F32,
            None,
        )],
        vec![WeightGroup::new(
            group,
            WeightGroupKind::LanguageModelHead,
            vec![WeightGroupMember::new(tensor, TensorRole::Weight)],
        )],
        vec![
            Operation::new(OperationKind::FinalNormalization, vec![]),
            Operation::new(OperationKind::LanguageModelHead, vec![group]),
        ],
    ) {
        Ok(v) => v,
        Err(e) => panic!("{e:?}"),
    };
    let execution = ExecutionContext::new(
        ExecutionTraceId::new(84),
        TokenId::new(7),
        TokenPosition::new(11),
    );
    let input = OperationInput::Activation {
        execution,
        activation: ActivationId::new(99),
    };
    let actions =
        match Scheduler::next_actions(&plan, 1, &ResidencyManager::new([group]), Some(input), None)
        {
            Ok(v) => v,
            Err(e) => panic!("{e:?}"),
        };
    assert_eq!(
        actions,
        vec![
            SchedulerAction::EnsureHost {
                group,
                operation_index: 1,
                execution
            },
            SchedulerAction::EnsureDevice {
                group,
                operation_index: 1,
                execution
            },
            SchedulerAction::Execute {
                operation_index: 1,
                input
            }
        ]
    );
}

#[test]
fn head_actions_preserve_activation_and_distinct_positions_in_one_trace() {
    let plan = match ModelPlan::new(
        "head",
        vec![],
        vec![],
        vec![Operation::new(OperationKind::LanguageModelHead, vec![])],
    ) {
        Ok(value) => value,
        Err(error) => panic!("{error:?}"),
    };
    for position in [0, 9] {
        let execution = ExecutionContext::new(
            ExecutionTraceId::new(42),
            TokenId::new(7),
            TokenPosition::new(position),
        );
        let input = OperationInput::Activation {
            execution,
            activation: ActivationId::new(3),
        };
        let actions = match Scheduler::next_actions(
            &plan,
            0,
            &ResidencyManager::new([]),
            Some(input),
            None,
        ) {
            Ok(value) => value,
            Err(error) => panic!("{error:?}"),
        };
        assert_eq!(
            actions,
            vec![SchedulerAction::Execute {
                operation_index: 0,
                input
            }]
        );
        assert_eq!(input.execution().execution_trace_id().value(), 42);
        assert_eq!(input.execution().token_id().value(), 7);
        assert_eq!(input.execution().token_position().value(), position);
    }
}

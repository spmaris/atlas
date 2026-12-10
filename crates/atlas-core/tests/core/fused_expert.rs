use atlas_core::*;

use crate::qwen4_support::{bf16, id};

// hidden 4, intermediate 3
fn plan() -> ExpertPlan {
    match ExpertPlan::new(
        4,
        3,
        0.,
        RoutingWeightSource::Normalized,
        RoutingWeightPlacement::AfterDown,
    ) {
        Ok(value) => value.with_fused_gate_up(),
        Err(error) => panic!("{error}"),
    }
}

fn spec(rows: u64) -> TensorSpec {
    bf16(1, &[rows, 4])
}

#[test]
fn fused_projection_requires_gate_then_up_rows() {
    assert_eq!(
        plan().validate_projection(TensorRole::ExpertGateUpWeight, &spec(6)),
        Ok(())
    );
    assert_eq!(
        plan().validate_projection(TensorRole::ExpertGateUpWeight, &spec(3)),
        Err(ExpertPlanError::Contract)
    );
    assert_eq!(
        plan().validate_projection(TensorRole::ExpertGateWeight, &spec(3)),
        Err(ExpertPlanError::Contract)
    );
}

#[test]
fn unfused_plan_rejects_the_fused_role() {
    let unfused = match ExpertPlan::new(
        4,
        3,
        0.,
        RoutingWeightSource::Normalized,
        RoutingWeightPlacement::AfterDown,
    ) {
        Ok(value) => value,
        Err(error) => panic!("{error}"),
    };
    assert!(!unfused.has_fused_gate_up());
    assert_eq!(
        unfused.validate_projection(TensorRole::ExpertGateUpWeight, &spec(6)),
        Err(ExpertPlanError::Contract)
    );
}

fn tensors(gate_up_rows: u64, shared_gate: &[u64]) -> Vec<TensorSpec> {
    vec![
        bf16(1, &[2, gate_up_rows, 4]),
        bf16(2, &[2, 4, 3]),
        bf16(3, &[3, 4]),
        bf16(4, &[3, 4]),
        bf16(5, &[4, 3]),
        bf16(6, shared_gate),
    ]
}

fn groups(gated_member: bool) -> Vec<WeightGroup> {
    let expert = |group: u64, index: u64| {
        WeightGroup::new(
            id(group),
            WeightGroupKind::Expert {
                layer: 0,
                expert: index as u32,
            },
            vec![
                WeightGroupMember::slice(TensorId::new(1), TensorRole::ExpertGateUpWeight, index),
                WeightGroupMember::slice(TensorId::new(2), TensorRole::ExpertDownWeight, index),
            ],
        )
    };
    let mut shared = vec![
        WeightGroupMember::new(TensorId::new(3), TensorRole::ExpertGateWeight),
        WeightGroupMember::new(TensorId::new(4), TensorRole::ExpertUpWeight),
        WeightGroupMember::new(TensorId::new(5), TensorRole::ExpertDownWeight),
    ];
    if gated_member {
        shared.push(WeightGroupMember::new(
            TensorId::new(6),
            TensorRole::SharedExpertGateWeight,
        ));
    }
    vec![
        expert(0, 0),
        expert(1, 1),
        WeightGroup::new(id(2), WeightGroupKind::SharedExpert { layer: 0 }, shared),
    ]
}

fn build(
    tensors: Vec<TensorSpec>,
    groups: Vec<WeightGroup>,
    expert: ExpertPlan,
) -> Result<ModelPlan, PlanError> {
    let operations = vec![
        Operation::with_routed_weights(
            OperationKind::SparseExperts { layer: 0 },
            vec![id(2)],
            vec![id(0), id(1)],
            1,
        )
        .with_expert_execution(expert.with_shared_group(id(2))),
    ];
    ModelPlan::new("experts", tensors, groups, operations)
}

#[test]
fn fused_experts_with_a_gated_shared_expert_validate() {
    let gated = plan().with_gated_shared_expert();
    assert!(gated.has_gated_shared_expert());
    assert!(build(tensors(6, &[1, 4]), groups(true), gated).is_ok());
}

#[test]
fn rejects_wrong_fused_rows_and_gate_mismatches() {
    let gated = plan().with_gated_shared_expert();
    assert!(matches!(
        build(tensors(5, &[1, 4]), groups(true), gated),
        Err(PlanError::Expert { .. })
    ));
    assert!(matches!(
        build(tensors(6, &[2, 4]), groups(true), gated),
        Err(PlanError::Expert { .. })
    ));
    assert!(matches!(
        build(tensors(6, &[1, 4]), groups(false), gated),
        Err(PlanError::Expert { .. })
    ));
    assert!(matches!(
        build(tensors(6, &[1, 4]), groups(true), plan()),
        Err(PlanError::Expert { .. })
    ));
}

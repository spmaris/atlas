use atlas_core::{
    ModelPlan, Operation, OperationKind, PlanError, StoredDType, TensorId, TensorRole, TensorSpec,
    WeightGroup, WeightGroupId, WeightGroupKind, WeightGroupMember,
};

const EMBEDDING: WeightGroupId = WeightGroupId::new(0);
const HEAD: WeightGroupId = WeightGroupId::new(1);
const DRAFT_INPUT: WeightGroupId = WeightGroupId::new(2);

fn tensor(name: &str, shape: Vec<u64>) -> TensorSpec {
    TensorSpec::new(
        TensorId::from_name(name),
        name,
        shape,
        StoredDType::Bf16,
        None,
    )
}

fn member(name: &str, role: TensorRole) -> WeightGroupMember {
    WeightGroupMember::new(TensorId::from_name(name), role)
}

fn trunk_plan() -> ModelPlan {
    let tensors = vec![
        tensor("embed", vec![4, 2]),
        tensor("head", vec![4, 2]),
        tensor("draft.norm_e", vec![2]),
        tensor("draft.norm_h", vec![2]),
        tensor("draft.fc_e", vec![2, 2]),
        tensor("draft.fc_h", vec![2, 2]),
    ];
    let groups = vec![
        WeightGroup::new(
            EMBEDDING,
            WeightGroupKind::Embedding,
            vec![member("embed", TensorRole::Weight)],
        ),
        WeightGroup::new(
            HEAD,
            WeightGroupKind::LanguageModelHead,
            vec![member("head", TensorRole::Weight)],
        ),
        WeightGroup::new(
            DRAFT_INPUT,
            WeightGroupKind::DraftInput,
            vec![
                member("draft.norm_e", TensorRole::DraftEmbeddingNormalization),
                member("draft.norm_h", TensorRole::DraftHiddenNormalization),
                member("draft.fc_e", TensorRole::DraftEmbeddingProjection),
                member("draft.fc_h", TensorRole::DraftHiddenProjection),
            ],
        ),
    ];
    let operations = vec![
        Operation::new(OperationKind::Embedding, vec![EMBEDDING]),
        Operation::new(OperationKind::LanguageModelHead, vec![HEAD]),
    ];
    match ModelPlan::new("draft", tensors, groups, operations) {
        Ok(plan) => plan,
        Err(error) => panic!("unexpected plan error: {error:?}"),
    }
}

fn draft_operations() -> Vec<Operation> {
    vec![
        Operation::new(OperationKind::DraftInput, vec![DRAFT_INPUT]),
        Operation::new(OperationKind::LanguageModelHead, vec![HEAD]),
    ]
}

fn drafted_plan() -> ModelPlan {
    match trunk_plan().with_draft(draft_operations()) {
        Ok(plan) => plan,
        Err(error) => panic!("unexpected plan error: {error:?}"),
    }
}

#[test]
fn a_draft_segment_may_reuse_a_trunk_group() {
    let plan = drafted_plan();
    assert!(plan.has_draft());
    assert_eq!(plan.trunk_len(), 2);
    assert_eq!(plan.operations().len(), 2);
    assert_eq!(plan.draft_operations().len(), 2);
    assert_eq!(plan.walk_operations().len(), 4);
    assert_eq!(plan.walk_operations()[2].kind(), &OperationKind::DraftInput);
}

#[test]
fn draft_weight_groups_exclude_groups_the_trunk_uses() {
    let plan = drafted_plan();
    assert!(plan.draft_weight_groups().iter().eq([&DRAFT_INPUT]));
    assert!(plan.is_draft_group(DRAFT_INPUT));
    assert!(!plan.is_draft_group(HEAD));
    assert!(!plan.is_draft_group(EMBEDDING));
}

#[test]
fn a_plan_without_a_draft_reports_none() {
    let plan = trunk_plan();
    assert!(!plan.has_draft());
    assert!(plan.draft_operations().is_empty());
    assert!(plan.draft_weight_groups().is_empty());
    assert_eq!(plan.walk_operations().len(), plan.operations().len());
}

#[test]
fn draft_operation_errors_carry_the_global_index() {
    let unknown = WeightGroupId::new(99);
    let result = trunk_plan().with_draft(vec![
        Operation::new(OperationKind::DraftInput, vec![DRAFT_INPUT]),
        Operation::new(OperationKind::LanguageModelHead, vec![unknown]),
    ]);
    assert!(matches!(
        result,
        Err(PlanError::UnknownWeightGroup { operation: 3, group }) if group == unknown
    ));
}

#[test]
fn a_draft_input_with_the_wrong_group_kind_is_refused_at_its_global_index() {
    let result =
        trunk_plan().with_draft(vec![Operation::new(OperationKind::DraftInput, vec![HEAD])]);
    assert!(matches!(
        result,
        Err(PlanError::DraftInput { operation: 2 })
    ));
}

#[test]
fn a_draft_input_in_the_trunk_is_refused() {
    let tensors = vec![tensor("head", vec![4, 2])];
    let groups = vec![WeightGroup::new(
        HEAD,
        WeightGroupKind::LanguageModelHead,
        vec![member("head", TensorRole::Weight)],
    )];
    let operations = vec![Operation::new(OperationKind::DraftInput, vec![HEAD])];
    assert!(matches!(
        ModelPlan::new("trunk", tensors, groups, operations),
        Err(PlanError::DraftInput { operation: 0 })
    ));
}

#[test]
fn a_second_or_empty_draft_is_refused() {
    assert!(matches!(
        drafted_plan().with_draft(draft_operations()),
        Err(PlanError::DuplicateDraft)
    ));
    assert!(matches!(
        trunk_plan().with_draft(Vec::new()),
        Err(PlanError::EmptyDraft)
    ));
}

#[test]
fn a_duplicate_group_id_still_errors() {
    let tensors = vec![tensor("embed", vec![4, 2])];
    let group = || {
        WeightGroup::new(
            EMBEDDING,
            WeightGroupKind::Embedding,
            vec![member("embed", TensorRole::Weight)],
        )
    };
    assert!(matches!(
        ModelPlan::new("dup", tensors, vec![group(), group()], Vec::new()),
        Err(PlanError::DuplicateWeightGroup { id }) if id == EMBEDDING
    ));
}

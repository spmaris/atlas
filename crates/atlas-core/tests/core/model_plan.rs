use atlas_core::{
    LogicalElementKind, ModelPlan, Operation, OperationKind, PackedElementOrder,
    PackedTensorLayout, PlanError, QuantizationMetadata, StoredDType, TensorId, TensorRole,
    TensorSpec, WeightGroup, WeightGroupId, WeightGroupKind, WeightGroupMember,
};

#[test]
fn model_plan_rejects_a_weight_group_with_an_unknown_tensor() {
    let group = WeightGroup::new(
        WeightGroupId::new(1),
        WeightGroupKind::Normalization,
        vec![WeightGroupMember::new(TensorId::new(7), TensorRole::Weight)],
    );
    let result = ModelPlan::new("broken", Vec::new(), vec![group], Vec::new());

    assert!(matches!(result, Err(PlanError::UnknownTensor { .. })));
}

#[test]
fn tensor_ids_are_stable_functions_of_logical_names() {
    assert_eq!(
        TensorId::from_name("layers.7.ffn.experts.42.w1.weight"),
        TensorId::from_name("layers.7.ffn.experts.42.w1.weight")
    );
    assert_ne!(
        TensorId::from_name("layers.7.ffn.experts.42.w1.weight"),
        TensorId::from_name("layers.7.ffn.experts.43.w1.weight")
    );
}

#[test]
fn model_plan_resolves_tensor_and_weight_group_by_stable_identity() {
    let tensor_id = TensorId::new(77);
    let group_id = WeightGroupId::new(91);
    let tensor = TensorSpec::new(tensor_id, "lookup.weight", vec![3], StoredDType::U8, None);
    let group = WeightGroup::new(
        group_id,
        WeightGroupKind::Embedding,
        vec![WeightGroupMember::new(tensor_id, TensorRole::Weight)],
    );
    let plan = match ModelPlan::new("lookup", vec![tensor], vec![group], Vec::new()) {
        Ok(value) => value,
        Err(error) => panic!("unexpected plan error: {error:?}"),
    };

    assert_eq!(
        plan.tensor(tensor_id).map(TensorSpec::name),
        Some("lookup.weight")
    );
    assert_eq!(
        plan.weight_group(group_id).map(WeightGroup::id),
        Some(group_id)
    );
    assert!(plan.tensor(TensorId::new(78)).is_none());
    assert!(plan.weight_group(WeightGroupId::new(92)).is_none());
}

#[test]
fn model_plan_reports_a_tensor_id_collision_between_different_names() {
    let id = TensorId::new(17);
    let first = TensorSpec::new(id, "first.weight", vec![1], StoredDType::F32, None);
    let second = TensorSpec::new(id, "second.weight", vec![1], StoredDType::F32, None);

    let result = ModelPlan::new("collision", vec![first, second], Vec::new(), Vec::new());

    assert!(matches!(
        result,
        Err(PlanError::TensorIdCollision {
            id: collision_id,
            first_name,
            second_name,
        }) if collision_id == id && first_name == "first.weight" && second_name == "second.weight"
    ));
}

#[test]
fn model_plan_rejects_an_expert_group_missing_a_projection_role() {
    let gate = TensorSpec::new(
        TensorId::from_name("gate"),
        "gate",
        vec![1],
        StoredDType::F32,
        None,
    );
    let up = TensorSpec::new(
        TensorId::from_name("up"),
        "up",
        vec![1],
        StoredDType::F32,
        None,
    );
    let group = WeightGroup::new(
        WeightGroupId::new(0),
        WeightGroupKind::Expert {
            layer: 0,
            expert: 0,
        },
        vec![
            WeightGroupMember::new(gate.id(), TensorRole::ExpertGateWeight),
            WeightGroupMember::new(up.id(), TensorRole::ExpertUpWeight),
        ],
    );

    let result = ModelPlan::new("missing-role", vec![gate, up], vec![group], Vec::new());

    assert!(matches!(
        result,
        Err(PlanError::MissingExpertTensorRole {
            role: TensorRole::ExpertDownWeight,
            ..
        })
    ));
}

#[test]
fn model_plan_rejects_duplicate_expert_projection_roles() {
    let first_gate = TensorSpec::new(
        TensorId::from_name("gate.one"),
        "gate.one",
        vec![1],
        StoredDType::F32,
        None,
    );
    let second_gate = TensorSpec::new(
        TensorId::from_name("gate.two"),
        "gate.two",
        vec![1],
        StoredDType::F32,
        None,
    );
    let up = TensorSpec::new(
        TensorId::from_name("up"),
        "up",
        vec![1],
        StoredDType::F32,
        None,
    );
    let down = TensorSpec::new(
        TensorId::from_name("down"),
        "down",
        vec![1],
        StoredDType::F32,
        None,
    );
    let group = WeightGroup::new(
        WeightGroupId::new(0),
        WeightGroupKind::Expert {
            layer: 0,
            expert: 0,
        },
        vec![
            WeightGroupMember::new(first_gate.id(), TensorRole::ExpertGateWeight),
            WeightGroupMember::new(second_gate.id(), TensorRole::ExpertGateWeight),
            WeightGroupMember::new(up.id(), TensorRole::ExpertUpWeight),
            WeightGroupMember::new(down.id(), TensorRole::ExpertDownWeight),
        ],
    );

    let result = ModelPlan::new(
        "duplicate-role",
        vec![first_gate, second_gate, up, down],
        vec![group],
        Vec::new(),
    );

    assert!(matches!(
        result,
        Err(PlanError::DuplicateTensorRole {
            role: TensorRole::ExpertGateWeight,
            ..
        })
    ));
}

#[test]
fn quantized_expert_projection_requires_its_typed_scale_member() {
    let scale = TensorSpec::new(
        TensorId::from_name("gate.scale"),
        "gate.scale",
        vec![1, 1],
        StoredDType::F32,
        None,
    );
    let gate = TensorSpec::new(
        TensorId::from_name("gate.weight"),
        "gate.weight",
        vec![1, 1],
        StoredDType::F32,
        Some(QuantizationMetadata::new_block([1, 1], Some(scale.id()))),
    );
    let up = TensorSpec::new(
        TensorId::from_name("up"),
        "up",
        vec![1],
        StoredDType::F32,
        None,
    );
    let down = TensorSpec::new(
        TensorId::from_name("down"),
        "down",
        vec![1],
        StoredDType::F32,
        None,
    );
    let group = WeightGroup::new(
        WeightGroupId::new(0),
        WeightGroupKind::Expert {
            layer: 0,
            expert: 0,
        },
        vec![
            WeightGroupMember::new(gate.id(), TensorRole::ExpertGateWeight),
            WeightGroupMember::new(up.id(), TensorRole::ExpertUpWeight),
            WeightGroupMember::new(down.id(), TensorRole::ExpertDownWeight),
        ],
    );

    let result = ModelPlan::new(
        "missing-scale-role",
        vec![gate, scale, up, down],
        vec![group],
        Vec::new(),
    );

    assert!(matches!(
        result,
        Err(PlanError::MissingExpertTensorRole {
            role: TensorRole::ExpertGateScale,
            ..
        })
    ));
}

#[test]
fn quantization_scale_shape_must_match_logical_block_geometry() {
    let scale = TensorSpec::new(
        TensorId::from_name("expert.w1.scale"),
        "expert.w1.scale",
        vec![2048, 128],
        StoredDType::F8E8M0,
        None,
    );
    let weight = TensorSpec::new(
        TensorId::from_name("expert.w1.weight"),
        "expert.w1.weight",
        vec![2048, 2048],
        StoredDType::I8,
        Some(QuantizationMetadata::new_block(
            [128, 128],
            Some(scale.id()),
        )),
    );

    let result = ModelPlan::new(
        "wrong-expert-geometry",
        vec![weight, scale],
        Vec::new(),
        Vec::new(),
    );

    assert!(matches!(
        result,
        Err(PlanError::QuantizationScaleShapeMismatch {
            expected,
            actual,
            ..
        }) if expected == vec![16, 16] && actual == vec![2048, 128]
    ));
}

#[test]
fn packed_fp4_layout_keeps_physical_shape_and_validates_logical_scale_geometry() {
    let scale = TensorSpec::new(
        TensorId::from_name("expert.w1.scale"),
        "expert.w1.scale",
        vec![2048, 128],
        StoredDType::F8E8M0,
        None,
    );
    let weight = TensorSpec::new_packed(
        TensorId::from_name("expert.w1.weight"),
        "expert.w1.weight",
        vec![2048, 2048],
        StoredDType::I8,
        Some(QuantizationMetadata::new_block([1, 32], Some(scale.id()))),
        PackedTensorLayout::new(
            LogicalElementKind::Float4E2M1,
            vec![2048, 4096],
            1,
            2,
            PackedElementOrder::LowThenHigh,
        ),
    );

    assert_eq!(weight.shape(), &[2048, 2048]);
    assert_eq!(weight.logical_shape(), &[2048, 4096]);
    assert_eq!(
        weight.logical_element_kind(),
        LogicalElementKind::Float4E2M1
    );
    let result = ModelPlan::new("packed-expert", vec![weight, scale], Vec::new(), Vec::new());
    assert!(result.is_ok());
}

#[test]
fn packed_fp4_layout_rejects_a_container_shape_that_cannot_hold_the_logical_tensor() {
    let weight = TensorSpec::new_packed(
        TensorId::from_name("expert.w1.weight"),
        "expert.w1.weight",
        vec![2048, 2047],
        StoredDType::I8,
        None,
        PackedTensorLayout::new(
            LogicalElementKind::Float4E2M1,
            vec![2048, 4096],
            1,
            2,
            PackedElementOrder::LowThenHigh,
        ),
    );

    let result = ModelPlan::new("invalid-packed", vec![weight], Vec::new(), Vec::new());

    assert!(matches!(
        result,
        Err(PlanError::PackedShapeMismatch { axis: 1, .. })
    ));
}

#[test]
fn routed_operation_separates_required_groups_from_candidates() {
    let required = WeightGroupId::new(1);
    let candidates = [WeightGroupId::new(2), WeightGroupId::new(3)];
    let operation = Operation::with_routed_weights(
        OperationKind::SparseExperts { layer: 0 },
        vec![required],
        candidates.to_vec(),
        1,
    );

    assert_eq!(
        operation.required_weight_groups().collect::<Vec<_>>(),
        vec![required]
    );
    let routed = match operation.routed_weight_groups() {
        Some(value) => value,
        None => panic!("routed candidate set missing"),
    };
    assert_eq!(routed.candidates().collect::<Vec<_>>(), candidates);
    assert_eq!(routed.max_active(), 1);
}

fn valid_expert_group(group_id: WeightGroupId) -> (Vec<TensorSpec>, WeightGroup) {
    let gate = TensorSpec::new(
        TensorId::from_name("routed.gate"),
        "routed.gate",
        vec![1],
        StoredDType::F32,
        None,
    );
    let up = TensorSpec::new(
        TensorId::from_name("routed.up"),
        "routed.up",
        vec![1],
        StoredDType::F32,
        None,
    );
    let down = TensorSpec::new(
        TensorId::from_name("routed.down"),
        "routed.down",
        vec![1],
        StoredDType::F32,
        None,
    );
    let group = WeightGroup::new(
        group_id,
        WeightGroupKind::Expert {
            layer: 0,
            expert: 0,
        },
        vec![
            WeightGroupMember::new(gate.id(), TensorRole::ExpertGateWeight),
            WeightGroupMember::new(up.id(), TensorRole::ExpertUpWeight),
            WeightGroupMember::new(down.id(), TensorRole::ExpertDownWeight),
        ],
    );
    (vec![gate, up, down], group)
}

#[test]
fn expert_group_cannot_be_an_unconditional_operation_requirement() {
    let group_id = WeightGroupId::new(1);
    let (tensors, group) = valid_expert_group(group_id);
    let operation = Operation::new(OperationKind::Attention { layer: 0 }, vec![group_id]);

    let result = ModelPlan::new("required-expert", tensors, vec![group], vec![operation]);

    assert!(matches!(
        result,
        Err(PlanError::ExpertGroupRequiredUnconditionally {
            operation: 0,
            group,
        }) if group == group_id
    ));
}

#[test]
fn sparse_expert_operation_requires_a_routed_candidate_set() {
    let operation = Operation::new(OperationKind::SparseExperts { layer: 0 }, Vec::new());

    let result = ModelPlan::new("missing-routed", Vec::new(), Vec::new(), vec![operation]);

    assert!(matches!(
        result,
        Err(PlanError::MissingRoutedWeightGroups { operation: 0 })
    ));
}

#[test]
fn routed_candidate_must_be_an_expert_group() {
    let tensor = TensorSpec::new(
        TensorId::from_name("norm"),
        "norm",
        vec![1],
        StoredDType::F32,
        None,
    );
    let group_id = WeightGroupId::new(1);
    let group = WeightGroup::new(
        group_id,
        WeightGroupKind::Normalization,
        vec![WeightGroupMember::new(
            tensor.id(),
            TensorRole::Normalization,
        )],
    );
    let operation = Operation::with_routed_weights(
        OperationKind::SparseExperts { layer: 0 },
        Vec::new(),
        vec![group_id],
        1,
    );

    let result = ModelPlan::new(
        "non-expert-route",
        vec![tensor],
        vec![group],
        vec![operation],
    );

    assert!(matches!(
        result,
        Err(PlanError::NonExpertRoutedCandidate {
            operation: 0,
            group,
        }) if group == group_id
    ));
}

#[test]
fn non_sparse_operation_cannot_carry_routed_candidates() {
    let group_id = WeightGroupId::new(1);
    let (tensors, group) = valid_expert_group(group_id);
    let operation = Operation::with_routed_weights(
        OperationKind::Attention { layer: 0 },
        Vec::new(),
        vec![group_id],
        1,
    );

    let result = ModelPlan::new("unexpected-routed", tensors, vec![group], vec![operation]);

    assert!(matches!(
        result,
        Err(PlanError::UnexpectedRoutedWeightGroups { operation: 0 })
    ));
}

#[test]
fn sub_byte_dtype_reports_its_actual_bit_width() {
    assert_eq!(StoredDType::F4.bits_per_element(), 4);
}

fn expert_group_at(group_id: u64, expert: u32) -> (Vec<TensorSpec>, WeightGroup) {
    let mut tensors = Vec::new();
    let mut members = Vec::new();
    for (name, role) in [
        ("gate", TensorRole::ExpertGateWeight),
        ("up", TensorRole::ExpertUpWeight),
        ("down", TensorRole::ExpertDownWeight),
    ] {
        let full = format!("group{group_id}.experts.{expert}.{name}");
        let spec = TensorSpec::new(
            TensorId::from_name(&full),
            full,
            vec![1],
            StoredDType::F32,
            None,
        );
        members.push(WeightGroupMember::new(spec.id(), role));
        tensors.push(spec);
    }
    (
        tensors,
        WeightGroup::new(
            WeightGroupId::new(group_id),
            WeightGroupKind::Expert { layer: 0, expert },
            members,
        ),
    )
}

fn sparse_plan_over(experts: &[u32]) -> Result<ModelPlan, PlanError> {
    let mut tensors = Vec::new();
    let mut groups = Vec::new();
    let mut candidates = Vec::new();
    for (position, expert) in experts.iter().enumerate() {
        let (mut group_tensors, group) = expert_group_at(position as u64 + 1, *expert);
        tensors.append(&mut group_tensors);
        candidates.push(group.id());
        groups.push(group);
    }
    ModelPlan::new(
        "candidate-order",
        tensors,
        groups,
        vec![Operation::with_routed_weights(
            OperationKind::SparseExperts { layer: 0 },
            Vec::new(),
            candidates,
            1,
        )],
    )
}

#[test]
fn routed_candidates_must_be_in_strictly_ascending_expert_order() {
    match sparse_plan_over(&[0, 3, 7]) {
        Ok(_) => {}
        Err(error) => panic!("ascending candidates with gaps must be accepted: {error:?}"),
    }
    assert!(matches!(
        sparse_plan_over(&[0, 2, 1]),
        Err(PlanError::UnorderedRoutedCandidates {
            operation: 0,
            group,
            expert: 1,
            previous: 2,
        }) if group == WeightGroupId::new(3)
    ));
    assert!(matches!(
        sparse_plan_over(&[2, 1, 0]),
        Err(PlanError::UnorderedRoutedCandidates {
            operation: 0,
            group,
            expert: 1,
            previous: 2,
        }) if group == WeightGroupId::new(2)
    ));
}

#[test]
fn routed_candidates_cannot_repeat_an_expert_index() {
    assert!(matches!(
        sparse_plan_over(&[4, 4]),
        Err(PlanError::UnorderedRoutedCandidates {
            operation: 0,
            expert: 4,
            previous: 4,
            ..
        })
    ));
}

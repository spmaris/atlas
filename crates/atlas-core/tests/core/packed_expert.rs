use atlas_core::*;

// hidden 64, intermediate 32, two experts.
const HIDDEN: u64 = 64;
const INTERMEDIATE: u64 = 32;
const GATE_UP: u64 = 1;
const GATE_UP_SCALE: u64 = 2;
const GATE_UP_TENSOR_SCALE: u64 = 3;
const DOWN: u64 = 4;
const DOWN_SCALE: u64 = 5;
const DOWN_TENSOR_SCALE: u64 = 6;

struct Pack {
    block: u32,
    scale_dtype: StoredDType,
    storage: StoredDType,
    tensor_scales: bool,
}

fn e4m3() -> Pack {
    Pack {
        block: 16,
        scale_dtype: StoredDType::F8E4M3,
        storage: StoredDType::U8,
        tensor_scales: true,
    }
}

fn e8m0() -> Pack {
    Pack {
        block: 32,
        scale_dtype: StoredDType::F8E8M0,
        storage: StoredDType::I8,
        tensor_scales: false,
    }
}

fn spec(id: u64, shape: &[u64], dtype: StoredDType) -> TensorSpec {
    TensorSpec::new(
        TensorId::new(id),
        format!("t{id}"),
        shape.to_vec(),
        dtype,
        None,
    )
}

fn packed(pack: &Pack, id: u64, rows: u64, columns: u64, scale: u64) -> TensorSpec {
    TensorSpec::new_packed(
        TensorId::new(id),
        format!("t{id}"),
        vec![2, rows, columns / 2],
        pack.storage,
        Some(QuantizationMetadata::new_block(
            [1, pack.block],
            Some(TensorId::new(scale)),
        )),
        PackedTensorLayout::new(
            LogicalElementKind::Float4E2M1,
            vec![2, rows, columns],
            2,
            2,
            PackedElementOrder::LowThenHigh,
        ),
    )
}

fn tensors(pack: &Pack) -> Vec<TensorSpec> {
    let b = u64::from(pack.block);
    let mut tensors = vec![
        packed(pack, GATE_UP, 2 * INTERMEDIATE, HIDDEN, GATE_UP_SCALE),
        spec(
            GATE_UP_SCALE,
            &[2, 2 * INTERMEDIATE, HIDDEN / b],
            pack.scale_dtype,
        ),
        packed(pack, DOWN, HIDDEN, INTERMEDIATE, DOWN_SCALE),
        spec(DOWN_SCALE, &[2, HIDDEN, INTERMEDIATE / b], pack.scale_dtype),
    ];
    if pack.tensor_scales {
        tensors.push(spec(GATE_UP_TENSOR_SCALE, &[2], StoredDType::F32));
        tensors.push(spec(DOWN_TENSOR_SCALE, &[2], StoredDType::F32));
    }
    tensors
}

fn members(pack: &Pack, expert: u64) -> Vec<WeightGroupMember> {
    let slice = |tensor, role| WeightGroupMember::slice(TensorId::new(tensor), role, expert);
    let mut members = vec![
        slice(GATE_UP, TensorRole::ExpertGateUpWeight),
        slice(GATE_UP_SCALE, TensorRole::ExpertGateUpScale),
        slice(DOWN, TensorRole::ExpertDownWeight),
        slice(DOWN_SCALE, TensorRole::ExpertDownScale),
    ];
    if pack.tensor_scales {
        members.push(slice(
            GATE_UP_TENSOR_SCALE,
            TensorRole::ExpertGateUpTensorScale,
        ));
        members.push(slice(DOWN_TENSOR_SCALE, TensorRole::ExpertDownTensorScale));
    }
    members
}

fn plan(tensors: Vec<TensorSpec>, members: Vec<WeightGroupMember>) -> Result<ModelPlan, PlanError> {
    let metadata = match ExpertPlan::new(
        HIDDEN,
        INTERMEDIATE,
        0.,
        RoutingWeightSource::Normalized,
        RoutingWeightPlacement::AfterDown,
    ) {
        Ok(value) => value.with_fused_gate_up(),
        Err(error) => panic!("unexpected expert plan error: {error:?}"),
    };
    ModelPlan::new(
        "packed",
        tensors,
        vec![WeightGroup::new(
            WeightGroupId::new(0),
            WeightGroupKind::Expert {
                layer: 0,
                expert: 1,
            },
            members,
        )],
        vec![
            Operation::with_routed_weights(
                OperationKind::SparseExperts { layer: 0 },
                vec![],
                vec![WeightGroupId::new(0)],
                1,
            )
            .with_expert_execution(metadata),
        ],
    )
}

fn without(mut members: Vec<WeightGroupMember>, role: TensorRole) -> Vec<WeightGroupMember> {
    members.retain(|member| member.role() != role);
    members
}

#[test]
fn an_e4m3_block_16_group_with_tensor_scales_is_accepted() {
    let pack = e4m3();
    let result = plan(tensors(&pack), members(&pack, 1));
    assert!(result.is_ok(), "{result:?}");
}

#[test]
fn an_e8m0_block_32_group_with_i8_storage_is_accepted() {
    let pack = e8m0();
    let result = plan(tensors(&pack), members(&pack, 0));
    assert!(result.is_ok(), "{result:?}");
}

#[test]
fn an_e4m3_group_without_its_tensor_scales_is_refused() {
    let pack = e4m3();
    for role in [
        TensorRole::ExpertGateUpTensorScale,
        TensorRole::ExpertDownTensorScale,
    ] {
        let refused = plan(tensors(&pack), without(members(&pack, 1), role));
        assert!(
            matches!(refused, Err(PlanError::Expert { .. })),
            "{refused:?}"
        );
    }
}

#[test]
fn an_e8m0_group_with_a_tensor_scale_is_refused() {
    let pack = e8m0();
    let mut tensors = tensors(&pack);
    tensors.push(spec(GATE_UP_TENSOR_SCALE, &[2], StoredDType::F32));
    let mut members = members(&pack, 1);
    members.push(WeightGroupMember::slice(
        TensorId::new(GATE_UP_TENSOR_SCALE),
        TensorRole::ExpertGateUpTensorScale,
        1,
    ));
    assert!(matches!(
        plan(tensors, members),
        Err(PlanError::Expert { .. })
    ));
}

#[test]
fn block_size_and_scale_dtype_must_agree() {
    // Block 16 with E8M0 scales, and block 32 with E4M3 scales.
    let mixed = Pack {
        scale_dtype: StoredDType::F8E8M0,
        ..e4m3()
    };
    assert!(matches!(
        plan(tensors(&mixed), members(&mixed, 1)),
        Err(PlanError::Expert { .. })
    ));
    let mixed = Pack {
        scale_dtype: StoredDType::F8E4M3,
        ..e8m0()
    };
    assert!(matches!(
        plan(tensors(&mixed), members(&mixed, 1)),
        Err(PlanError::Expert { .. })
    ));
}

#[test]
fn a_tensor_scale_must_be_one_f32_element() {
    let pack = e4m3();
    let mut wrong = tensors(&pack);
    wrong.retain(|tensor| tensor.id() != TensorId::new(DOWN_TENSOR_SCALE));
    wrong.push(spec(DOWN_TENSOR_SCALE, &[2], StoredDType::Bf16));
    assert!(matches!(
        plan(wrong, members(&pack, 1)),
        Err(PlanError::Expert { .. })
    ));
}

#[test]
fn the_gate_up_scale_member_must_be_the_quantization_scale_tensor() {
    let pack = e4m3();
    let mut tensors = tensors(&pack);
    tensors.push(spec(
        7,
        &[2, 2 * INTERMEDIATE, HIDDEN / 16],
        StoredDType::F8E4M3,
    ));
    let mut members = without(members(&pack, 1), TensorRole::ExpertGateUpScale);
    members.push(WeightGroupMember::slice(
        TensorId::new(7),
        TensorRole::ExpertGateUpScale,
        1,
    ));
    assert!(matches!(
        plan(tensors, members),
        Err(PlanError::ExpertScaleRoleMismatch { .. })
    ));
}

#[test]
fn a_missing_gate_up_scale_member_is_refused() {
    let pack = e4m3();
    assert!(matches!(
        plan(
            tensors(&pack),
            without(members(&pack, 1), TensorRole::ExpertGateUpScale)
        ),
        Err(PlanError::MissingExpertTensorRole { .. })
    ));
}

#[test]
fn a_packed_weight_sliced_along_its_packed_axis_is_refused() {
    let pack = e4m3();
    let mut tensors = tensors(&pack);
    tensors[0] = TensorSpec::new_packed(
        TensorId::new(GATE_UP),
        "t1",
        vec![INTERMEDIATE, HIDDEN],
        StoredDType::U8,
        None,
        PackedTensorLayout::new(
            LogicalElementKind::Float4E2M1,
            vec![2 * INTERMEDIATE, HIDDEN],
            0,
            2,
            PackedElementOrder::LowThenHigh,
        ),
    );
    assert!(matches!(
        plan(tensors, members(&pack, 1)),
        Err(PlanError::InvalidMember {
            source: MemberError::SlicePackedLeadingAxis,
            ..
        })
    ));
}

#[test]
fn a_fused_scale_tensor_must_match_the_blocked_logical_shape() {
    let pack = e4m3();
    let mut tensors = tensors(&pack);
    tensors[1] = spec(
        GATE_UP_SCALE,
        &[2, 2 * INTERMEDIATE, HIDDEN / 32],
        StoredDType::F8E4M3,
    );
    assert!(matches!(
        plan(tensors, members(&pack, 1)),
        Err(PlanError::QuantizationScaleShapeMismatch { .. })
    ));
}

#[test]
fn packed_storage_other_than_i8_or_u8_is_refused() {
    let pack = Pack {
        storage: StoredDType::Bf16,
        ..e4m3()
    };
    assert!(matches!(
        plan(tensors(&pack), members(&pack, 1)),
        Err(PlanError::InvalidPackedStorageDType { .. })
    ));
}

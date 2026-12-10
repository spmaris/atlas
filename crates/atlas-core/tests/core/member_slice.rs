use atlas_core::*;

fn bf16(name: &str, shape: &[u64]) -> TensorSpec {
    TensorSpec::new(
        TensorId::from_name(name),
        name,
        shape.to_vec(),
        StoredDType::Bf16,
        None,
    )
}

#[test]
fn a_whole_member_resolves_to_its_tensor_at_offset_zero() {
    let tensor = bf16("whole", &[3, 5]);
    let member = WeightGroupMember::new(tensor.id(), TensorRole::Weight);
    let view = match member.resolve(&tensor) {
        Ok(value) => value,
        Err(error) => panic!("unexpected member error: {error:?}"),
    };
    assert_eq!(view.shape(), [3, 5]);
    assert_eq!((view.byte_offset(), view.byte_len()), (0, 30));
    assert_eq!(view.tensor_byte_len(), 30);
}

#[test]
fn a_slice_resolves_to_one_leading_index_of_the_tensor() {
    let tensor = bf16("fused", &[4, 3, 5]);
    for index in 0..4 {
        let member = WeightGroupMember::slice(tensor.id(), TensorRole::ExpertDownWeight, index);
        let view = match member.resolve(&tensor) {
            Ok(value) => value,
            Err(error) => panic!("unexpected member error: {error:?}"),
        };
        assert_eq!(view.shape(), [3, 5]);
        assert_eq!(view.spec().stored_dtype(), StoredDType::Bf16);
        assert_eq!(view.byte_offset(), index * 30);
        assert_eq!(view.byte_len(), 30);
        assert_eq!(view.tensor_byte_len(), 120);
    }
}

#[test]
fn a_slice_is_refused_unless_it_is_a_byte_aligned_index_of_a_sliceable_tensor() {
    let resolve = |tensor: &TensorSpec, index: u64| {
        WeightGroupMember::slice(tensor.id(), TensorRole::Weight, index)
            .resolve(tensor)
            .map(|view| view.byte_len())
    };
    assert_eq!(
        resolve(&bf16("rank0", &[]), 0),
        Err(MemberError::SliceRankTooLow { rank: 0 })
    );
    assert_eq!(
        resolve(&bf16("fused", &[4, 2]), 4),
        Err(MemberError::SliceIndexOutOfRange {
            index: 4,
            extent: 4
        })
    );
    assert_eq!(resolve(&bf16("fused", &[4, 2]), 3), Ok(4));
    let packed = TensorSpec::new_packed(
        TensorId::from_name("packed"),
        "packed",
        vec![4, 2],
        StoredDType::U8,
        None,
        PackedTensorLayout::new(
            LogicalElementKind::Float4E2M1,
            vec![4, 4],
            0,
            2,
            PackedElementOrder::LowThenHigh,
        ),
    );
    assert_eq!(
        resolve(&packed, 0),
        Err(MemberError::SlicePackedLeadingAxis)
    );
    let nibbles = TensorSpec::new(
        TensorId::from_name("nibbles"),
        "nibbles",
        vec![4, 3],
        StoredDType::F4,
        None,
    );
    assert_eq!(resolve(&nibbles, 0), Err(MemberError::SliceNotByteAligned));
    assert_eq!(
        resolve(&bf16("huge", &[u64::MAX, 2, 2]), 0),
        Err(MemberError::ByteLengthOverflow)
    );
}

fn expert_plan(
    tensors: Vec<TensorSpec>,
    members: Vec<WeightGroupMember>,
) -> Result<ModelPlan, PlanError> {
    let metadata = match ExpertPlan::new(
        2,
        3,
        0.,
        RoutingWeightSource::Normalized,
        RoutingWeightPlacement::AfterDown,
    ) {
        Ok(value) => value,
        Err(error) => panic!("unexpected expert plan error: {error:?}"),
    };
    ModelPlan::new(
        "sliced",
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

fn sliced_members(gate_up: &TensorSpec, down: &TensorSpec, index: u64) -> Vec<WeightGroupMember> {
    vec![
        WeightGroupMember::slice(gate_up.id(), TensorRole::ExpertGateWeight, index),
        WeightGroupMember::slice(down.id(), TensorRole::ExpertUpWeight, index),
        WeightGroupMember::slice(down.id(), TensorRole::ExpertDownWeight, index),
    ]
}

#[test]
fn expert_projections_are_validated_against_the_effective_slice_shape() {
    let gate = bf16("gate", &[4, 3, 2]);
    let up = bf16("up", &[4, 3, 2]);
    let down = bf16("down", &[4, 2, 3]);
    let members = |index| {
        vec![
            WeightGroupMember::slice(gate.id(), TensorRole::ExpertGateWeight, index),
            WeightGroupMember::slice(up.id(), TensorRole::ExpertUpWeight, index),
            WeightGroupMember::slice(down.id(), TensorRole::ExpertDownWeight, index),
        ]
    };
    let tensors = || vec![gate.clone(), up.clone(), down.clone()];
    assert!(expert_plan(tensors(), members(0)).is_ok());
    assert!(expert_plan(tensors(), members(3)).is_ok());
    // The same tensors in other groups with other indices are fine; only the
    // effective shape matters, so a transposed fused tensor is refused.
    let transposed = bf16("down", &[4, 3, 2]);
    assert!(matches!(
        expert_plan(vec![gate.clone(), up.clone(), transposed], members(0)),
        Err(PlanError::Expert { .. })
    ));
    // The whole fused tensor is not a `[3, 2]` projection.
    let whole = vec![
        WeightGroupMember::new(gate.id(), TensorRole::ExpertGateWeight),
        WeightGroupMember::new(up.id(), TensorRole::ExpertUpWeight),
        WeightGroupMember::new(down.id(), TensorRole::ExpertDownWeight),
    ];
    assert!(matches!(
        expert_plan(tensors(), whole),
        Err(PlanError::Expert { .. })
    ));
}

#[test]
fn plan_construction_refuses_each_invalid_slice() {
    let fused = bf16("fused", &[4, 3, 2]);
    let down = bf16("down", &[4, 2, 3]);
    let refused = |tensors: Vec<TensorSpec>, members: Vec<WeightGroupMember>| match expert_plan(
        tensors, members,
    ) {
        Err(PlanError::InvalidMember { source, .. }) => source,
        other => panic!("expected an invalid member, got {other:?}"),
    };
    assert_eq!(
        refused(
            vec![fused.clone(), down.clone()],
            sliced_members(&fused, &down, 4)
        ),
        MemberError::SliceIndexOutOfRange {
            index: 4,
            extent: 4
        }
    );
    let scalar = bf16("scalar", &[]);
    assert_eq!(
        refused(
            vec![scalar.clone(), down.clone()],
            sliced_members(&scalar, &down, 0)
        ),
        MemberError::SliceRankTooLow { rank: 0 }
    );
}

#[test]
fn a_whole_member_rounds_sub_byte_dtypes_up_and_checks_overflow() {
    let nibbles = TensorSpec::new(
        TensorId::from_name("nibbles"),
        "nibbles",
        vec![3],
        StoredDType::F4,
        None,
    );
    let member = WeightGroupMember::new(nibbles.id(), TensorRole::Weight);
    assert_eq!(member.resolve(&nibbles).map(|view| view.byte_len()), Ok(2));
    let huge = TensorSpec::new(
        TensorId::from_name("huge"),
        "huge",
        vec![u64::MAX, 2],
        StoredDType::U8,
        None,
    );
    let member = WeightGroupMember::new(huge.id(), TensorRole::Weight);
    assert_eq!(
        member.resolve(&huge).map(|view| view.byte_len()),
        Err(MemberError::ByteLengthOverflow)
    );
}

#[test]
fn a_rank_one_slice_is_one_element_of_shape_one() {
    let tensor = TensorSpec::new(
        TensorId::from_name("tensor_scale"),
        "tensor_scale",
        vec![5],
        StoredDType::F32,
        None,
    );
    let view = match WeightGroupMember::slice(tensor.id(), TensorRole::Weight, 3).resolve(&tensor) {
        Ok(value) => value,
        Err(error) => panic!("unexpected member error: {error:?}"),
    };
    assert_eq!(view.shape(), [1]);
    assert_eq!((view.byte_offset(), view.byte_len()), (12, 4));
    assert_eq!(view.tensor_byte_len(), 20);
}

#[test]
fn a_packed_slice_keeps_the_layout_without_its_leading_axis() {
    let scale = TensorId::from_name("scales");
    let packed = TensorSpec::new_packed(
        TensorId::from_name("packed"),
        "packed",
        vec![3, 4, 8],
        StoredDType::U8,
        Some(QuantizationMetadata::new_block([1, 16], Some(scale))),
        PackedTensorLayout::new(
            LogicalElementKind::Float4E2M1,
            vec![3, 4, 16],
            2,
            2,
            PackedElementOrder::LowThenHigh,
        ),
    );
    let view = match WeightGroupMember::slice(packed.id(), TensorRole::ExpertDownWeight, 2)
        .resolve(&packed)
    {
        Ok(value) => value,
        Err(error) => panic!("unexpected member error: {error:?}"),
    };
    assert_eq!(view.shape(), [4, 8]);
    assert_eq!(view.spec().logical_shape(), [4, 16]);
    assert_eq!((view.byte_offset(), view.byte_len()), (64, 32));
    let layout = match view.spec().packed_layout() {
        Some(value) => value,
        None => panic!("the slice keeps its packed layout"),
    };
    assert_eq!(layout.packed_axis(), 1);
    assert_eq!(layout.elements_per_storage_element(), 2);
    assert_eq!(
        layout.logical_element_kind(),
        LogicalElementKind::Float4E2M1
    );
    let quantization = match view.spec().quantization() {
        Some(value) => value,
        None => panic!("the slice keeps its quantization"),
    };
    assert_eq!(quantization.block_size(), [1, 16]);
    assert_eq!(quantization.scale(), Some(scale));
}

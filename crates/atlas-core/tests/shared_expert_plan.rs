use atlas_core::*;

fn ok<T, E: std::fmt::Debug>(r: Result<T, E>) -> T {
    r.unwrap()
}

const HIDDEN: u64 = 2;
const INTERMEDIATE: u64 = 3;
const SHARED: WeightGroupId = WeightGroupId::new(1);

#[derive(Clone, Copy)]
enum Flavor {
    Fp8,
    F32,
    Bf16,
}

struct Case {
    tensors: Vec<TensorSpec>,
    members: Vec<WeightGroupMember>,
}

fn projection_shape(index: usize) -> Vec<u64> {
    if index == 2 {
        vec![HIDDEN, INTERMEDIATE]
    } else {
        vec![INTERMEDIATE, HIDDEN]
    }
}

fn scale_shape(shape: &[u64]) -> Vec<u64> {
    vec![shape[0].div_ceil(128), shape[1].div_ceil(128)]
}

fn shared_case(flavor: Flavor) -> Case {
    let mut tensors = vec![];
    let mut members = vec![];
    let roles = [
        (
            TensorRole::ExpertGateWeight,
            TensorRole::ExpertGateScale,
            "w1",
        ),
        (TensorRole::ExpertUpWeight, TensorRole::ExpertUpScale, "w3"),
        (
            TensorRole::ExpertDownWeight,
            TensorRole::ExpertDownScale,
            "w2",
        ),
    ];
    for (index, (weight_role, scale_role, name)) in roles.into_iter().enumerate() {
        let weight = TensorId::new(100 + index as u64 * 2);
        let scale = TensorId::new(101 + index as u64 * 2);
        let shape = projection_shape(index);
        match flavor {
            Flavor::Fp8 => {
                tensors.push(TensorSpec::new(
                    weight,
                    format!("shared.{name}.weight"),
                    shape.clone(),
                    StoredDType::F8E4M3,
                    Some(QuantizationMetadata::new_block([128, 128], Some(scale))),
                ));
                tensors.push(TensorSpec::new(
                    scale,
                    format!("shared.{name}.scale"),
                    scale_shape(&shape),
                    StoredDType::F8E8M0,
                    None,
                ));
                members.push(WeightGroupMember::new(weight, weight_role));
                members.push(WeightGroupMember::new(scale, scale_role));
            }
            Flavor::F32 | Flavor::Bf16 => {
                tensors.push(TensorSpec::new(
                    weight,
                    format!("shared.{name}.weight"),
                    shape,
                    if matches!(flavor, Flavor::F32) {
                        StoredDType::F32
                    } else {
                        StoredDType::Bf16
                    },
                    None,
                ));
                members.push(WeightGroupMember::new(weight, weight_role));
            }
        }
    }
    Case { tensors, members }
}

fn replace_tensor(case: &mut Case, id: u64, change: impl FnOnce(&TensorSpec) -> TensorSpec) {
    for tensor in &mut case.tensors {
        if tensor.id() == TensorId::new(id) {
            *tensor = change(tensor);
            return;
        }
    }
    panic!("tensor {id}");
}

struct Plan {
    declared: Option<WeightGroupId>,
    required: Vec<WeightGroupId>,
    kind: WeightGroupKind,
    layer: u32,
}

impl Plan {
    fn valid() -> Self {
        Self {
            declared: Some(SHARED),
            required: vec![SHARED],
            kind: WeightGroupKind::SharedExpert { layer: 0 },
            layer: 0,
        }
    }
}

fn build(case: &Case, plan: &Plan) -> Result<ModelPlan, PlanError> {
    let mut tensors = case.tensors.clone();
    let mut routed = vec![];
    for i in 0..3_u64 {
        let id = TensorId::new(i);
        tensors.push(TensorSpec::new(
            id,
            format!("routed{i}"),
            projection_shape(i as usize),
            StoredDType::F32,
            None,
        ));
        routed.push(WeightGroupMember::new(
            id,
            [
                TensorRole::ExpertGateWeight,
                TensorRole::ExpertUpWeight,
                TensorRole::ExpertDownWeight,
            ][i as usize],
        ));
    }
    let mut expert = ok(ExpertPlan::new(
        HIDDEN,
        INTERMEDIATE,
        0.,
        RoutingWeightSource::Normalized,
        RoutingWeightPlacement::BeforeDown,
    ));
    if let Some(group) = plan.declared {
        expert = expert.with_shared_group(group);
    }
    ModelPlan::new(
        "shared-expert",
        tensors,
        vec![
            WeightGroup::new(
                WeightGroupId::new(0),
                WeightGroupKind::Expert {
                    layer: plan.layer,
                    expert: 0,
                },
                routed,
            ),
            WeightGroup::new(SHARED, plan.kind.clone(), case.members.clone()),
        ],
        vec![
            Operation::with_routed_weights(
                OperationKind::SparseExperts { layer: 0 },
                plan.required.clone(),
                vec![WeightGroupId::new(0)],
                1,
            )
            .with_expert_execution(expert),
        ],
    )
}

fn expect_shared_error(result: Result<ModelPlan, PlanError>, expected: ExpertPlanError) {
    match result {
        Err(PlanError::Expert {
            operation: 0,
            source,
        }) => assert_eq!(source, expected),
        other => panic!("expected {expected:?}, got {:?}", other.map(|_| ())),
    }
}

#[test]
fn shared_group_is_declared_on_the_expert_plan_and_part_of_its_identity() {
    let plain = ok(ExpertPlan::new(
        HIDDEN,
        INTERMEDIATE,
        7.,
        RoutingWeightSource::Normalized,
        RoutingWeightPlacement::BeforeDown,
    ));
    assert_eq!(plain.shared_group(), None);
    let shared = plain.with_shared_group(SHARED);
    assert_eq!(shared.shared_group(), Some(SHARED));
    assert_ne!(plain, shared);
    assert_eq!(shared, plain.with_shared_group(SHARED));
    assert_eq!(
        (
            shared.hidden_size(),
            shared.intermediate_size(),
            shared.clamp_limit()
        ),
        (HIDDEN, INTERMEDIATE, 7.)
    );
}

#[test]
fn fp8_f32_and_bf16_shared_projections_are_accepted() {
    for flavor in [Flavor::Fp8, Flavor::F32, Flavor::Bf16] {
        let plan = ok(build(&shared_case(flavor), &Plan::valid()));
        let declared = plan.operations()[0].expert_execution();
        assert_eq!(declared.and_then(ExpertPlan::shared_group), Some(SHARED));
    }
}

#[test]
fn an_undeclared_shared_group_is_not_validated_and_keeps_the_plan_accepted() {
    // The plan layer only validates what an ExpertPlan declares; whether a
    // required SharedExpert group is executed is the harness audit's question.
    let mut plan = Plan::valid();
    plan.declared = None;
    ok(build(&shared_case(Flavor::Fp8), &plan));
}

#[test]
fn the_declared_group_must_be_a_required_shared_expert_group_of_the_same_layer() {
    let case = shared_case(Flavor::Fp8);
    let mut not_required = Plan::valid();
    not_required.required = vec![];
    expect_shared_error(build(&case, &not_required), ExpertPlanError::SharedGroup);

    let mut unknown = Plan::valid();
    unknown.declared = Some(WeightGroupId::new(77));
    expect_shared_error(build(&case, &unknown), ExpertPlanError::SharedGroup);

    let mut other_layer = Plan::valid();
    other_layer.kind = WeightGroupKind::SharedExpert { layer: 1 };
    expect_shared_error(build(&case, &other_layer), ExpertPlanError::SharedGroup);

    let mut auxiliary = Plan::valid();
    auxiliary.kind = WeightGroupKind::FeedForwardAuxiliary { layer: 0 };
    expect_shared_error(build(&case, &auxiliary), ExpertPlanError::SharedGroup);

    let mut routed = Plan::valid();
    routed.kind = WeightGroupKind::Expert {
        layer: 0,
        expert: 5,
    };
    routed.required = vec![];
    expect_shared_error(build(&case, &routed), ExpertPlanError::SharedGroup);
}

#[test]
fn shared_projection_shapes_must_match_the_expert_geometry() {
    for (index, wrong) in [
        (0_u64, vec![INTERMEDIATE + 1, HIDDEN]),
        (1, vec![INTERMEDIATE, HIDDEN + 1]),
        (2, vec![INTERMEDIATE, HIDDEN]),
    ] {
        for flavor in [Flavor::F32, Flavor::Fp8] {
            let mut case = shared_case(flavor);
            let weight = 100 + index * 2;
            replace_tensor(&mut case, weight, |spec| {
                TensorSpec::new(
                    spec.id(),
                    spec.name().to_owned(),
                    wrong.clone(),
                    spec.stored_dtype(),
                    spec.quantization().cloned(),
                )
            });
            if matches!(flavor, Flavor::Fp8) {
                // Keep the scale consistent with the wrong weight so only the
                // geometry is at fault.
                replace_tensor(&mut case, weight + 1, |spec| {
                    TensorSpec::new(
                        spec.id(),
                        spec.name().to_owned(),
                        scale_shape(&wrong),
                        spec.stored_dtype(),
                        None,
                    )
                });
            }
            expect_shared_error(
                build(&case, &Plan::valid()),
                ExpertPlanError::SharedProjection,
            );
        }
    }
}

#[test]
fn shared_projection_dtypes_are_f32_bf16_or_e4m3_only() {
    for dtype in [
        StoredDType::I8,
        StoredDType::U8,
        StoredDType::F8E5M2,
        StoredDType::F8E8M0,
    ] {
        let mut case = shared_case(Flavor::F32);
        replace_tensor(&mut case, 100, |spec| {
            TensorSpec::new(
                spec.id(),
                spec.name().to_owned(),
                spec.shape().to_vec(),
                dtype,
                None,
            )
        });
        expect_shared_error(
            build(&case, &Plan::valid()),
            ExpertPlanError::SharedProjection,
        );
    }
    let mut case = shared_case(Flavor::Fp8);
    replace_tensor(&mut case, 100, |spec| {
        TensorSpec::new(
            spec.id(),
            spec.name().to_owned(),
            spec.shape().to_vec(),
            StoredDType::F8E5M2,
            spec.quantization().cloned(),
        )
    });
    expect_shared_error(
        build(&case, &Plan::valid()),
        ExpertPlanError::SharedProjection,
    );
}

#[test]
fn fp8_shared_projections_need_a_linked_ue8m0_128_block_scale_of_the_right_shape() {
    let mut case = shared_case(Flavor::Fp8);
    replace_tensor(&mut case, 100, |spec| {
        TensorSpec::new(
            spec.id(),
            spec.name().to_owned(),
            spec.shape().to_vec(),
            spec.stored_dtype(),
            Some(QuantizationMetadata::new_block(
                [64, 64],
                Some(TensorId::new(101)),
            )),
        )
    });
    expect_shared_error(
        build(&case, &Plan::valid()),
        ExpertPlanError::SharedProjection,
    );

    let mut case = shared_case(Flavor::Fp8);
    replace_tensor(&mut case, 103, |spec| {
        TensorSpec::new(
            spec.id(),
            spec.name().to_owned(),
            spec.shape().to_vec(),
            StoredDType::F32,
            None,
        )
    });
    expect_shared_error(
        build(&case, &Plan::valid()),
        ExpertPlanError::SharedProjection,
    );

    let mut case = shared_case(Flavor::Fp8);
    replace_tensor(&mut case, 105, |spec| {
        TensorSpec::new(
            spec.id(),
            spec.name().to_owned(),
            vec![2, 1],
            spec.stored_dtype(),
            None,
        )
    });
    // Already rejected by the generic quantization check before the
    // expert-specific one runs.
    assert!(matches!(
        build(&case, &Plan::valid()),
        Err(PlanError::QuantizationScaleShapeMismatch { .. })
    ));

    let mut case = shared_case(Flavor::Fp8);
    replace_tensor(&mut case, 100, |spec| {
        TensorSpec::new(
            spec.id(),
            spec.name().to_owned(),
            spec.shape().to_vec(),
            spec.stored_dtype(),
            Some(QuantizationMetadata::new_block(
                [128, 128],
                Some(TensorId::new(103)),
            )),
        )
    });
    expect_shared_error(
        build(&case, &Plan::valid()),
        ExpertPlanError::SharedProjection,
    );

    let mut case = shared_case(Flavor::Fp8);
    replace_tensor(&mut case, 104, |spec| {
        TensorSpec::new(
            spec.id(),
            spec.name().to_owned(),
            spec.shape().to_vec(),
            spec.stored_dtype(),
            None,
        )
    });
    expect_shared_error(
        build(&case, &Plan::valid()),
        ExpertPlanError::SharedProjection,
    );
}

#[test]
fn shared_member_set_is_exactly_the_three_projections_and_their_scales() {
    let mut case = shared_case(Flavor::F32);
    case.members.pop();
    expect_shared_error(
        build(&case, &Plan::valid()),
        ExpertPlanError::SharedProjection,
    );

    let mut case = shared_case(Flavor::Fp8);
    case.members
        .retain(|m| m.role() != TensorRole::ExpertUpScale);
    expect_shared_error(
        build(&case, &Plan::valid()),
        ExpertPlanError::SharedProjection,
    );

    let mut case = shared_case(Flavor::Fp8);
    for member in &mut case.members {
        if member.role() == TensorRole::ExpertUpScale {
            *member = WeightGroupMember::new(member.tensor(), TensorRole::ExpertDownScale);
        }
    }
    expect_shared_error(
        build(&case, &Plan::valid()),
        ExpertPlanError::SharedProjection,
    );

    let mut case = shared_case(Flavor::F32);
    case.members.push(case.members[0]);
    expect_shared_error(
        build(&case, &Plan::valid()),
        ExpertPlanError::SharedProjection,
    );

    let mut case = shared_case(Flavor::F32);
    case.tensors.push(TensorSpec::new(
        TensorId::new(900),
        "shared.extra",
        vec![HIDDEN],
        StoredDType::F32,
        None,
    ));
    case.members.push(WeightGroupMember::new(
        TensorId::new(900),
        TensorRole::Auxiliary,
    ));
    expect_shared_error(
        build(&case, &Plan::valid()),
        ExpertPlanError::SharedProjection,
    );

    let mut case = shared_case(Flavor::F32);
    case.tensors.push(TensorSpec::new(
        TensorId::new(901),
        "shared.stray.scale",
        vec![1, 1],
        StoredDType::F8E8M0,
        None,
    ));
    case.members.push(WeightGroupMember::new(
        TensorId::new(901),
        TensorRole::ExpertGateScale,
    ));
    expect_shared_error(
        build(&case, &Plan::valid()),
        ExpertPlanError::SharedProjection,
    );
}

#[test]
fn packed_fp4_shared_projections_are_not_supported() {
    let mut case = shared_case(Flavor::F32);
    let weight = TensorId::new(100);
    let scale = TensorId::new(950);
    replace_tensor(&mut case, 100, |spec| {
        TensorSpec::new_packed(
            weight,
            spec.name().to_owned(),
            vec![INTERMEDIATE, HIDDEN / 2],
            StoredDType::I8,
            Some(QuantizationMetadata::new_block([1, 32], Some(scale))),
            PackedTensorLayout::new(
                LogicalElementKind::Float4E2M1,
                vec![INTERMEDIATE, HIDDEN],
                1,
                2,
                PackedElementOrder::LowThenHigh,
            ),
        )
    });
    case.tensors.push(TensorSpec::new(
        scale,
        "shared.w1.scale",
        vec![INTERMEDIATE, 1],
        StoredDType::F8E8M0,
        None,
    ));
    case.members
        .push(WeightGroupMember::new(scale, TensorRole::ExpertGateScale));
    expect_shared_error(
        build(&case, &Plan::valid()),
        ExpertPlanError::SharedProjection,
    );
}

use atlas_core::*;
fn ok<T, E: std::fmt::Debug>(r: Result<T, E>) -> T {
    match r {
        Ok(v) => v,
        Err(e) => panic!("{e:?}"),
    }
}
fn metadata() -> DenseAttentionPlan {
    ok(DenseAttentionPlan::new(4, 2, 2, 2, 1e-5, 10000.))
}
fn plan(roles: &[TensorRole]) -> Result<ModelPlan, PlanError> {
    let tensors = roles
        .iter()
        .enumerate()
        .map(|(i, role)| {
            TensorSpec::new(
                TensorId::new(i as u64),
                format!("t{i}"),
                if *role == TensorRole::Normalization {
                    vec![4]
                } else {
                    vec![4, 4]
                },
                StoredDType::F32,
                None,
            )
        })
        .collect();
    let group = WeightGroup::new(
        WeightGroupId::new(1),
        WeightGroupKind::Attention { layer: 0 },
        roles
            .iter()
            .enumerate()
            .map(|(i, role)| WeightGroupMember::new(TensorId::new(i as u64), *role))
            .collect(),
    );
    ModelPlan::new(
        "dense",
        tensors,
        vec![group],
        vec![Operation::with_attention(
            0,
            WeightGroupId::new(1),
            AttentionPlan::DensePrefix(metadata()),
        )],
    )
}
#[test]
fn dense_attention_requires_exact_unique_roles() {
    let roles = [
        TensorRole::Normalization,
        TensorRole::AttentionQueryWeight,
        TensorRole::AttentionKeyWeight,
        TensorRole::AttentionValueWeight,
        TensorRole::AttentionOutputWeight,
    ];
    assert!(plan(&roles).is_ok());
    for missing in 0..5 {
        let mut r = roles.to_vec();
        r.remove(missing);
        assert!(plan(&r).is_err());
    }
    let mut duplicate = roles.to_vec();
    duplicate.push(TensorRole::AttentionQueryWeight);
    assert!(plan(&duplicate).is_err());
}
#[test]
fn geometry_rejects_zero_mismatch_overflow_and_invalid_numerical_parameters() {
    for (hidden, heads, width, rotary, epsilon, base) in [
        (0, 1, 2, 2, 1e-5, 10000.),
        (4, 0, 2, 2, 1e-5, 10000.),
        (4, 2, 0, 2, 1e-5, 10000.),
        (4, 1, 2, 2, 1e-5, 10000.),
        (u64::MAX, u64::MAX, 2, 2, 1e-5, 10000.),
        (4, 2, 2, 0, 1e-5, 10000.),
        (4, 2, 2, 1, 1e-5, 10000.),
        (4, 2, 2, 4, 1e-5, 10000.),
        (4, 2, 2, 2, 0., 10000.),
        (4, 2, 2, 2, f32::NAN, 10000.),
        (4, 2, 2, 2, 1e-5, 1.),
        (4, 2, 2, 2, 1e-5, f32::INFINITY),
    ] {
        assert!(DenseAttentionPlan::new(hidden, heads, width, rotary, epsilon, base).is_err());
    }
}

#[test]
fn plan_validates_projection_shapes_dtypes_and_matching_layer() {
    let valid = ok(plan(&DENSE_ATTENTION_ROLES));
    for role in 0..5 {
        for case in 0..3 {
            let tensors = valid
                .tensors()
                .enumerate()
                .map(|(i, t)| {
                    if i == role {
                        TensorSpec::new(
                            t.id(),
                            t.name(),
                            if case == 0 {
                                vec![4, 1, 4]
                            } else if case == 1 {
                                vec![3, 4]
                            } else {
                                t.shape().to_vec()
                            },
                            if case == 2 {
                                StoredDType::F16
                            } else {
                                StoredDType::F32
                            },
                            None,
                        )
                    } else {
                        t.clone()
                    }
                })
                .collect();
            assert!(matches!(
                ModelPlan::new(
                    "bad",
                    tensors,
                    valid.weight_groups().cloned().collect(),
                    valid.operations().to_vec()
                ),
                Err(PlanError::Attention { .. })
            ));
        }
    }
    let operations = vec![Operation::with_attention(
        1,
        WeightGroupId::new(1),
        AttentionPlan::DensePrefix(metadata()),
    )];
    assert!(matches!(
        ModelPlan::new(
            "bad layer",
            valid.tensors().cloned().collect(),
            valid.weight_groups().cloned().collect(),
            operations
        ),
        Err(PlanError::Attention {
            source: AttentionPlanError::WeightGroup,
            ..
        })
    ));
    let tensors = valid
        .tensors()
        .map(|t| {
            TensorSpec::new(
                t.id(),
                t.name(),
                t.shape().to_vec(),
                StoredDType::Bf16,
                None,
            )
        })
        .collect();
    assert!(
        ModelPlan::new(
            "bf16",
            tensors,
            valid.weight_groups().cloned().collect(),
            valid.operations().to_vec()
        )
        .is_ok()
    );
}

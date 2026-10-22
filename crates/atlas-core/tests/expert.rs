use atlas_core::*;
#[test]
fn normalized_expert_input_requires_a_router_that_actually_produces_weights() {
    let build = |normalization| {
        let mut tensors = vec![];
        let mut members = vec![];
        for (i, role) in [
            TensorRole::ExpertGateWeight,
            TensorRole::ExpertUpWeight,
            TensorRole::ExpertDownWeight,
        ]
        .into_iter()
        .enumerate()
        {
            let id = TensorId::new(i as u64);
            tensors.push(TensorSpec::new(
                id,
                format!("{i}"),
                vec![2, 2],
                StoredDType::F32,
                None,
            ));
            members.push(WeightGroupMember::new(id, role));
        }
        tensors.push(TensorSpec::new(
            TensorId::new(3),
            "router",
            vec![1, 2],
            StoredDType::F32,
            None,
        ));
        ModelPlan::new(
            "expert",
            tensors,
            vec![
                WeightGroup::new(
                    WeightGroupId::new(0),
                    WeightGroupKind::Expert {
                        layer: 0,
                        expert: 0,
                    },
                    members,
                ),
                WeightGroup::new(
                    WeightGroupId::new(1),
                    WeightGroupKind::Router { layer: 0 },
                    vec![WeightGroupMember::new(TensorId::new(3), TensorRole::Weight)],
                ),
            ],
            vec![
                Operation::with_routing(
                    0,
                    WeightGroupId::new(1),
                    RoutingPlan::Dense(ok(DenseRoutingPlan::new(
                        2,
                        vec![WeightGroupId::new(0)],
                        1,
                        normalization,
                    ))),
                ),
                Operation::with_routed_weights(
                    OperationKind::SparseExperts { layer: 0 },
                    vec![],
                    vec![WeightGroupId::new(0)],
                    1,
                )
                .with_expert_execution(ok(ExpertPlan::new(
                    2,
                    2,
                    0.,
                    RoutingWeightSource::Normalized,
                    RoutingWeightPlacement::AfterDown,
                ))),
            ],
        )
    };
    assert!(build(RoutingNormalization::SelectedSoftmax).is_ok());
    assert!(build(RoutingNormalization::None).is_err());
}
fn ok<T, E: std::fmt::Debug>(r: Result<T, E>) -> T {
    r.unwrap()
}
#[test]
fn expert_geometry_and_semantics_are_checked_before_plan_execution() {
    assert!(
        ExpertPlan::new(
            0,
            2,
            0.,
            RoutingWeightSource::Normalized,
            RoutingWeightPlacement::AfterDown
        )
        .is_err()
    );
    assert!(
        ExpertPlan::new(
            u64::MAX,
            2,
            0.,
            RoutingWeightSource::Unit,
            RoutingWeightPlacement::AfterDown
        )
        .is_err()
    );
    assert!(
        ExpertPlan::new(
            2,
            3,
            f32::NAN,
            RoutingWeightSource::Unit,
            RoutingWeightPlacement::AfterDown
        )
        .is_err()
    );
    let p = ok(ExpertPlan::new(
        2,
        3,
        0.,
        RoutingWeightSource::Normalized,
        RoutingWeightPlacement::AfterDown,
    ));
    assert_eq!(
        (p.hidden_size(), p.intermediate_size(), p.clamp_limit()),
        (2, 3, 0.)
    );
    let make = |shape: Vec<u64>| {
        let mut ts = vec![];
        let mut ms = vec![];
        for (i, role) in [
            TensorRole::ExpertGateWeight,
            TensorRole::ExpertUpWeight,
            TensorRole::ExpertDownWeight,
        ]
        .into_iter()
        .enumerate()
        {
            let id = TensorId::new(i as u64);
            ts.push(TensorSpec::new(
                id,
                format!("{i}"),
                if i == 2 { shape.clone() } else { vec![3, 2] },
                StoredDType::F32,
                None,
            ));
            ms.push(WeightGroupMember::new(id, role));
        }
        ModelPlan::new(
            "expert",
            ts,
            vec![WeightGroup::new(
                WeightGroupId::new(0),
                WeightGroupKind::Expert {
                    layer: 0,
                    expert: 0,
                },
                ms,
            )],
            vec![
                Operation::with_routed_weights(
                    OperationKind::SparseExperts { layer: 0 },
                    vec![],
                    vec![WeightGroupId::new(0)],
                    1,
                )
                .with_expert_execution(p),
            ],
        )
    };
    assert!(make(vec![2, 3]).is_ok());
    assert!(matches!(make(vec![3, 2]), Err(PlanError::Expert { .. })));
}

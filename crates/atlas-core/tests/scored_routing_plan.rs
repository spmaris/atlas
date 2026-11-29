use atlas_core::*;

fn ok<T, E: std::fmt::Debug>(r: Result<T, E>) -> T {
    match r {
        Ok(v) => v,
        Err(e) => panic!("{e:?}"),
    }
}

const HIDDEN: u64 = 4;
const EXPERTS: u64 = 3;
const TOP_K: usize = 2;
const VOCABULARY: u64 = 5;

#[derive(Clone)]
struct Member {
    role: TensorRole,
    shape: Vec<u64>,
    dtype: StoredDType,
    quantized: bool,
}

fn member(role: TensorRole, shape: &[u64], dtype: StoredDType) -> Member {
    Member {
        role,
        shape: shape.to_vec(),
        dtype,
        quantized: false,
    }
}
fn weight() -> Member {
    member(TensorRole::Weight, &[EXPERTS, HIDDEN], StoredDType::Bf16)
}
fn bias() -> Member {
    member(
        TensorRole::RouterSelectionBias,
        &[EXPERTS],
        StoredDType::F32,
    )
}
fn table() -> Member {
    member(
        TensorRole::RouterHashTable,
        &[VOCABULARY, TOP_K as u64],
        StoredDType::I64,
    )
}

fn candidates() -> Vec<WeightGroupId> {
    (0..EXPERTS).map(WeightGroupId::new).collect()
}

fn scored_plan(bias: bool) -> RoutingPlan {
    RoutingPlan::Scored(ok(ScoredRoutingPlan::new(
        HIDDEN,
        candidates(),
        TOP_K,
        RoutingScore::SqrtSoftplus,
        bias,
        RoutingWeightNormalization::Sum,
        1.5,
    )))
}
fn hashed_plan() -> RoutingPlan {
    RoutingPlan::Hashed(ok(HashedRoutingPlan::new(
        HIDDEN,
        candidates(),
        TOP_K,
        VOCABULARY,
        RoutingScore::SqrtSoftplus,
        RoutingWeightNormalization::Sum,
        1.5,
    )))
}

fn expert_plan(source: RoutingWeightSource, hidden: u64) -> ExpertPlan {
    ok(ExpertPlan::new(
        hidden,
        2,
        0.,
        source,
        RoutingWeightPlacement::BeforeDown,
    ))
}

fn build(
    routing: RoutingPlan,
    members: Vec<Member>,
    expert: ExpertPlan,
    routed_top_k: usize,
) -> Result<ModelPlan, PlanError> {
    let mut tensors = Vec::new();
    let mut router_members = Vec::new();
    for (i, m) in members.iter().enumerate() {
        let id = TensorId::new(1000 + i as u64);
        let quantization = if m.quantized {
            Some(QuantizationMetadata::new(32, None))
        } else {
            None
        };
        tensors.push(TensorSpec::new(
            id,
            format!("router.{i}"),
            m.shape.clone(),
            m.dtype,
            quantization,
        ));
        router_members.push(WeightGroupMember::new(id, m.role));
    }
    let mut groups = vec![WeightGroup::new(
        WeightGroupId::new(50),
        WeightGroupKind::Router { layer: 0 },
        router_members,
    )];
    for e in 0..EXPERTS {
        let mut expert_members = Vec::new();
        for (i, role) in [
            TensorRole::ExpertGateWeight,
            TensorRole::ExpertUpWeight,
            TensorRole::ExpertDownWeight,
        ]
        .into_iter()
        .enumerate()
        {
            let id = TensorId::new(e * 10 + i as u64);
            let shape = if role == TensorRole::ExpertDownWeight {
                vec![HIDDEN, 2]
            } else {
                vec![2, HIDDEN]
            };
            tensors.push(TensorSpec::new(
                id,
                format!("expert.{e}.{i}"),
                shape,
                StoredDType::F32,
                None,
            ));
            expert_members.push(WeightGroupMember::new(id, role));
        }
        groups.push(WeightGroup::new(
            WeightGroupId::new(e),
            WeightGroupKind::Expert {
                layer: 0,
                expert: e as u32,
            },
            expert_members,
        ));
    }
    ModelPlan::new(
        "routing",
        tensors,
        groups,
        vec![
            Operation::with_routing(0, WeightGroupId::new(50), routing),
            Operation::with_routed_weights(
                OperationKind::SparseExperts { layer: 0 },
                vec![],
                candidates(),
                routed_top_k,
            )
            .with_expert_execution(expert),
        ],
    )
}

fn normalized() -> ExpertPlan {
    expert_plan(RoutingWeightSource::Normalized, HIDDEN)
}

fn routing_error(result: Result<ModelPlan, PlanError>) -> RoutingError {
    match result {
        Err(PlanError::Routing { operation, source }) => {
            assert_eq!(operation, 0);
            source
        }
        Err(other) => panic!("unexpected plan error {other:?}"),
        Ok(_) => panic!("the plan was accepted"),
    }
}

#[test]
fn valid_scored_and_hashed_router_groups_are_accepted() {
    ok(build(
        scored_plan(false),
        vec![weight()],
        normalized(),
        TOP_K,
    ));
    ok(build(
        scored_plan(true),
        vec![weight(), bias()],
        normalized(),
        TOP_K,
    ));
    ok(build(
        scored_plan(true),
        vec![bias(), weight()],
        normalized(),
        TOP_K,
    ));
    ok(build(
        hashed_plan(),
        vec![weight(), table()],
        normalized(),
        TOP_K,
    ));
    let mut f32_weight = weight();
    f32_weight.dtype = StoredDType::F32;
    ok(build(
        scored_plan(false),
        vec![f32_weight],
        normalized(),
        TOP_K,
    ));
}

#[test]
fn router_members_must_match_the_declaration_exactly() {
    let missing_weight = |role| RoutingError::RouterTensorRole { role };
    assert_eq!(
        routing_error(build(
            scored_plan(true),
            vec![weight()],
            normalized(),
            TOP_K
        )),
        missing_weight(TensorRole::RouterSelectionBias)
    );
    assert_eq!(
        routing_error(build(
            scored_plan(false),
            vec![weight(), bias()],
            normalized(),
            TOP_K
        )),
        missing_weight(TensorRole::RouterSelectionBias)
    );
    assert_eq!(
        routing_error(build(hashed_plan(), vec![weight()], normalized(), TOP_K)),
        missing_weight(TensorRole::RouterHashTable)
    );
    assert_eq!(
        routing_error(build(
            hashed_plan(),
            vec![weight(), table(), bias()],
            normalized(),
            TOP_K
        )),
        missing_weight(TensorRole::RouterSelectionBias)
    );
    assert_eq!(
        routing_error(build(
            scored_plan(false),
            vec![weight(), table()],
            normalized(),
            TOP_K
        )),
        missing_weight(TensorRole::RouterHashTable)
    );
    assert_eq!(
        routing_error(build(scored_plan(true), vec![bias()], normalized(), TOP_K)),
        missing_weight(TensorRole::Weight)
    );
    assert_eq!(
        routing_error(build(
            scored_plan(false),
            vec![weight(), weight()],
            normalized(),
            TOP_K
        )),
        missing_weight(TensorRole::Weight)
    );
    assert_eq!(
        routing_error(build(
            scored_plan(false),
            vec![
                weight(),
                member(TensorRole::Auxiliary, &[EXPERTS], StoredDType::F32)
            ],
            normalized(),
            TOP_K
        )),
        missing_weight(TensorRole::Auxiliary)
    );
}

#[test]
fn router_tensor_shapes_dtypes_and_quantization_are_checked() {
    let shape = |role| RoutingError::RouterTensorShape { role };
    let dtype = |role, dtype| RoutingError::RouterTensorDType { role, dtype };
    let with = |mut m: Member, f: &dyn Fn(&mut Member)| {
        f(&mut m);
        m
    };
    for wrong in [
        with(weight(), &|m| m.shape = vec![EXPERTS + 1, HIDDEN]),
        with(weight(), &|m| m.shape = vec![EXPERTS, HIDDEN + 1]),
        with(weight(), &|m| m.shape = vec![HIDDEN, EXPERTS]),
        with(weight(), &|m| m.shape = vec![EXPERTS * HIDDEN]),
        with(weight(), &|m| m.quantized = true),
    ] {
        assert_eq!(
            routing_error(build(scored_plan(false), vec![wrong], normalized(), TOP_K)),
            shape(TensorRole::Weight)
        );
    }
    for wrong in [StoredDType::F16, StoredDType::I64, StoredDType::F8E4M3] {
        assert_eq!(
            routing_error(build(
                scored_plan(false),
                vec![with(weight(), &|m| m.dtype = wrong)],
                normalized(),
                TOP_K
            )),
            dtype(TensorRole::Weight, wrong)
        );
    }
    for wrong in [
        with(bias(), &|m| m.shape = vec![EXPERTS + 1]),
        with(bias(), &|m| m.shape = vec![1, EXPERTS]),
    ] {
        assert_eq!(
            routing_error(build(
                scored_plan(true),
                vec![weight(), wrong],
                normalized(),
                TOP_K
            )),
            shape(TensorRole::RouterSelectionBias)
        );
    }
    for wrong in [StoredDType::Bf16, StoredDType::F64] {
        assert_eq!(
            routing_error(build(
                scored_plan(true),
                vec![weight(), with(bias(), &|m| m.dtype = wrong)],
                normalized(),
                TOP_K
            )),
            dtype(TensorRole::RouterSelectionBias, wrong)
        );
    }
    for wrong in [
        with(table(), &|m| m.shape = vec![VOCABULARY + 1, TOP_K as u64]),
        with(table(), &|m| m.shape = vec![VOCABULARY, TOP_K as u64 + 1]),
        with(table(), &|m| m.shape = vec![TOP_K as u64, VOCABULARY]),
        with(table(), &|m| m.shape = vec![VOCABULARY * TOP_K as u64]),
    ] {
        assert_eq!(
            routing_error(build(
                hashed_plan(),
                vec![weight(), wrong],
                normalized(),
                TOP_K
            )),
            shape(TensorRole::RouterHashTable)
        );
    }
    for wrong in [StoredDType::I32, StoredDType::U64, StoredDType::F32] {
        assert_eq!(
            routing_error(build(
                hashed_plan(),
                vec![weight(), with(table(), &|m| m.dtype = wrong)],
                normalized(),
                TOP_K
            )),
            dtype(TensorRole::RouterHashTable, wrong)
        );
    }
}

#[test]
fn router_must_agree_with_its_experts() {
    let contract = RoutingError::PlanContract;
    assert_eq!(
        routing_error(build(scored_plan(false), vec![weight()], normalized(), 1)),
        contract
    );
    for source in [RoutingWeightSource::Unit, RoutingWeightSource::RawScore] {
        assert_eq!(
            routing_error(build(
                scored_plan(false),
                vec![weight()],
                expert_plan(source, HIDDEN),
                TOP_K
            )),
            contract
        );
        assert_eq!(
            routing_error(build(
                hashed_plan(),
                vec![weight(), table()],
                expert_plan(source, HIDDEN),
                TOP_K
            )),
            contract
        );
    }
    // Hidden width mismatch between router and experts: the expert geometry is
    // validated first, so use a router that disagrees with the experts.
    let mismatched = RoutingPlan::Scored(ok(ScoredRoutingPlan::new(
        HIDDEN + 1,
        candidates(),
        TOP_K,
        RoutingScore::Sigmoid,
        false,
        RoutingWeightNormalization::None,
        1.,
    )));
    let mut wrong_weight = weight();
    wrong_weight.shape = vec![EXPERTS, HIDDEN + 1];
    assert_eq!(
        routing_error(build(mismatched, vec![wrong_weight], normalized(), TOP_K)),
        contract
    );
}

#[test]
fn router_candidates_must_be_this_layers_experts_in_declared_order() {
    let reordered = RoutingPlan::Scored(ok(ScoredRoutingPlan::new(
        HIDDEN,
        vec![
            WeightGroupId::new(1),
            WeightGroupId::new(0),
            WeightGroupId::new(2),
        ],
        TOP_K,
        RoutingScore::Sigmoid,
        false,
        RoutingWeightNormalization::None,
        1.,
    )));
    assert_eq!(
        routing_error(build(reordered, vec![weight()], normalized(), TOP_K)),
        RoutingError::PlanContract
    );
    let mismatched = RoutingPlan::Hashed(ok(HashedRoutingPlan::new(
        HIDDEN,
        candidates(),
        TOP_K,
        VOCABULARY + 1,
        RoutingScore::Sigmoid,
        RoutingWeightNormalization::None,
        1.,
    )));
    assert_eq!(
        routing_error(build(
            mismatched,
            vec![weight(), table()],
            normalized(),
            TOP_K
        )),
        RoutingError::RouterTensorShape {
            role: TensorRole::RouterHashTable
        }
    );
}

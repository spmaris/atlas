use super::*;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Variant {
    ScoredWithBias,
    ScoredWithoutBias,
    Hashed,
}

/// Router logits for the input `[2, 1]`: `[2, 1, 5]`.
pub(super) const ROUTER_WEIGHT: [f32; 6] = [1., 0., 0., 1., 2., 1.];
/// Selection bias: expert 0 outranks expert 2 despite its lower score.
pub(super) const BIAS: [f32; 3] = [3., 0., 0.];
pub(super) const VOCABULARY: u64 = 4;
/// Hash table `[4, 2]`: a table order that is not score order (token 0), a
/// valid row (token 1), a duplicate (token 2) and a negative id (token 3).
pub(super) const TABLE: [i64; 8] = [0, 2, 1, 2, 1, 1, 0, -4];
pub(super) const SCALE: f32 = 1.5;

pub(super) fn token_context(token: u64) -> ExecutionContext {
    ExecutionContext::new(
        ExecutionTraceId::new(502),
        TokenId::new(token),
        TokenPosition::new(0),
    )
}
pub(super) fn i64_bytes(v: &[i64]) -> Vec<u8> {
    v.iter().flat_map(|v| v.to_le_bytes()).collect()
}
pub(super) fn softplus_sqrt(x: f32) -> f32 {
    x.exp().ln_1p().sqrt()
}

pub(super) struct Scored {
    pub(super) _dir: tempfile::TempDir,
    pub(super) runtime: Runtime<ReferenceDeviceMemory>,
    pub(super) input: ActivationId,
    pub(super) router_group: WeightGroupId,
}

pub(super) fn scored_fixture(
    variant: Variant,
    capacity: u64,
    faults: ReferenceFaultPlan,
    warm_router: bool,
) -> Scored {
    let dir = ok(tempfile::tempdir());
    let path = dir.path().join("scored.safetensors");
    let mut fields = vec![];
    let mut data = vec![];
    let mut tensors = vec![];
    let mut groups = vec![];
    let mut append = |name: String,
                      shape: Vec<u64>,
                      dtype: (&str, StoredDType),
                      payload: Vec<u8>| {
        let id = TensorId::from_name(&name);
        let start = data.len();
        data.extend(payload);
        fields.push(format!(
            "\"{name}\":{{\"dtype\":\"{}\",\"shape\":{shape:?},\"data_offsets\":[{start},{}]}}",
            dtype.0,
            data.len()
        ));
        tensors.push(TensorSpec::new(id, name, shape, dtype.1, None));
        id
    };
    let f32_type = ("F32", StoredDType::F32);
    let embedding = append("embedding".into(), vec![1, 2], f32_type, bytes(&[2., 1.]));
    groups.push(WeightGroup::new(
        WeightGroupId::new(0),
        WeightGroupKind::Embedding,
        vec![WeightGroupMember::new(embedding, TensorRole::Weight)],
    ));
    let router = append(
        "router".into(),
        vec![3, 2],
        f32_type,
        bytes(&ROUTER_WEIGHT),
    );
    let mut router_members = vec![WeightGroupMember::new(router, TensorRole::Weight)];
    match variant {
        Variant::ScoredWithBias => {
            let bias = append("router.bias".into(), vec![3], f32_type, bytes(&BIAS));
            router_members.push(WeightGroupMember::new(bias, TensorRole::RouterSelectionBias));
        }
        Variant::ScoredWithoutBias => {}
        Variant::Hashed => {
            let table = append(
                "router.table".into(),
                vec![VOCABULARY, 2],
                ("I64", StoredDType::I64),
                i64_bytes(&TABLE),
            );
            router_members.push(WeightGroupMember::new(table, TensorRole::RouterHashTable));
        }
    }
    let router_group = WeightGroupId::new(1);
    groups.push(WeightGroup::new(
        router_group,
        WeightGroupKind::Router { layer: 0 },
        router_members,
    ));
    for expert in 0..3 {
        let mut members = vec![];
        for (i, role) in [
            TensorRole::ExpertGateWeight,
            TensorRole::ExpertUpWeight,
            TensorRole::ExpertDownWeight,
        ]
        .into_iter()
        .enumerate()
        {
            let id = append(
                format!("expert{expert}.{i}"),
                vec![1, 1],
                f32_type,
                bytes(&[expert as f32 + 1.]),
            );
            members.push(WeightGroupMember::new(id, role));
        }
        groups.push(WeightGroup::new(
            WeightGroupId::new(expert + 2),
            WeightGroupKind::Expert {
                layer: 0,
                expert: expert as u32,
            },
            members,
        ));
    }
    let candidates = vec![
        WeightGroupId::new(2),
        WeightGroupId::new(3),
        WeightGroupId::new(4),
    ];
    let routing = match variant {
        Variant::ScoredWithBias | Variant::ScoredWithoutBias => {
            RoutingPlan::Scored(ok(ScoredRoutingPlan::new(
                2,
                candidates.clone(),
                2,
                RoutingScore::SqrtSoftplus,
                variant == Variant::ScoredWithBias,
                RoutingWeightNormalization::Sum,
                SCALE,
            )))
        }
        Variant::Hashed => RoutingPlan::Hashed(ok(HashedRoutingPlan::new(
            2,
            candidates.clone(),
            2,
            VOCABULARY,
            RoutingScore::SqrtSoftplus,
            RoutingWeightNormalization::Sum,
            SCALE,
        ))),
    };
    let plan = ok(ModelPlan::new(
        "scored-routing",
        tensors,
        groups,
        vec![
            Operation::new(OperationKind::Embedding, vec![WeightGroupId::new(0)]),
            Operation::with_routing(0, router_group, routing),
            Operation::with_routed_weights(
                OperationKind::SparseExperts { layer: 0 },
                vec![],
                candidates,
                2,
            ),
        ],
    ));
    let header = format!("{{{}}}", fields.join(","));
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend(header.as_bytes());
    file.extend(data);
    ok(std::fs::write(&path, file));
    let mut runtime = ok(Runtime::new(
        plan,
        ok(CheckpointIndex::open(CheckpointSource::SingleFile(path))),
        HostStoreCapacity::new(256),
        ok(RuntimeDeviceCapacity::new(
            DeviceStoreCapacity::new(capacity),
            ActivationStoreCapacity::new(20),
        )),
        ReferenceDeviceMemory::with_reported_capacity_and_fault_plan(capacity + 20, faults),
    ));
    let mut input = None;
    for action in ok(runtime.next_actions(
        0,
        Some(OperationInput::Token {
            execution: token_context(0),
        }),
        None,
    )) {
        if let SchedulerActionOutcome::Executed { activation, .. } =
            ok(runtime.execute_embedding_scheduler_action(action))
        {
            input = Some(activation);
        }
    }
    if warm_router {
        for action in [
            SchedulerAction::EnsureHost {
                group: router_group,
                operation_index: 1,
                execution: token_context(0),
            },
            SchedulerAction::EnsureDevice {
                group: router_group,
                operation_index: 1,
                execution: token_context(0),
            },
        ] {
            ok(runtime.execute_scheduler_action(action));
        }
    }
    Scored {
        _dir: dir,
        runtime,
        input: input.expect("embedding"),
        router_group,
    }
}

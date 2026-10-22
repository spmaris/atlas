use super::*;
pub(super) fn ok<T, E: std::fmt::Debug>(r: Result<T, E>) -> T {
    r.unwrap()
}
pub(super) fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
pub(super) fn context(position: u64) -> ExecutionContext {
    ExecutionContext::new(
        ExecutionTraceId::new(604),
        TokenId::new(0),
        TokenPosition::new(position),
    )
}
pub(super) fn fixture(
    capacity: u64,
    faults: ReferenceFaultPlan,
) -> (
    tempfile::TempDir,
    Runtime<ReferenceDeviceMemory>,
    ActivationId,
    RoutingDecision,
) {
    fixture_backend(
        capacity,
        ReferenceDeviceMemory::with_reported_capacity_and_fault_plan(224 + capacity, faults),
    )
}
pub(super) fn fixture_backend<B: EmbeddingExecutionBackend>(
    capacity: u64,
    backend: B,
) -> (tempfile::TempDir, Runtime<B>, ActivationId, RoutingDecision) {
    let d = ok(tempfile::tempdir());
    let path = d.path().join("expert.safetensors");
    let mut tensors = vec![];
    let mut groups = vec![];
    let mut fields = vec![];
    let mut data = vec![];
    let mut add = |name: String, shape: Vec<u64>, values: &[f32]| {
        let id = TensorId::from_name(&name);
        let start = data.len();
        data.extend(bytes(values));
        fields.push(format!(
            "\"{name}\":{{\"dtype\":\"F32\",\"shape\":{shape:?},\"data_offsets\":[{start},{}]}}",
            data.len()
        ));
        tensors.push(TensorSpec::new(id, name, shape, StoredDType::F32, None));
        id
    };
    let embedding = add("embedding".into(), vec![1, 2], &[1., 2.]);
    groups.push(WeightGroup::new(
        WeightGroupId::new(0),
        WeightGroupKind::Embedding,
        vec![WeightGroupMember::new(embedding, TensorRole::Weight)],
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
            let values = match i {
                0 => vec![1., 0., 0., 0., 0., 0.],
                1 => vec![2. + expert as f32, 0., 0., 0., 0., 0.],
                _ => vec![1., 0., 0., 2., 0., 0.],
            };
            let id = add(
                format!("expert{expert}.{i}"),
                if i == 2 { vec![2, 3] } else { vec![3, 2] },
                &values,
            );
            members.push(WeightGroupMember::new(id, role));
        }
        groups.push(WeightGroup::new(
            WeightGroupId::new(expert + 1),
            WeightGroupKind::Expert {
                layer: 0,
                expert: expert as u32,
            },
            members,
        ));
    }
    let p = ok(ExpertPlan::new(
        2,
        3,
        0.,
        RoutingWeightSource::Normalized,
        RoutingWeightPlacement::AfterDown,
    ));
    let plan = ok(ModelPlan::new(
        "expert",
        tensors,
        groups,
        vec![
            Operation::new(OperationKind::Embedding, vec![WeightGroupId::new(0)]),
            Operation::with_routed_weights(
                OperationKind::SparseExperts { layer: 0 },
                vec![],
                vec![
                    WeightGroupId::new(1),
                    WeightGroupId::new(2),
                    WeightGroupId::new(3),
                ],
                2,
            )
            .with_expert_execution(p),
        ],
    ));
    let header = format!("{{{}}}", fields.join(","));
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend(header.as_bytes());
    file.extend(data);
    ok(std::fs::write(&path, file));
    let mut r = ok(Runtime::new(
        plan,
        ok(CheckpointIndex::open(CheckpointSource::SingleFile(path))),
        HostStoreCapacity::new(224),
        ok(RuntimeDeviceCapacity::new(
            DeviceStoreCapacity::new(224),
            ActivationStoreCapacity::new(capacity),
        )),
        backend,
    ));
    let mut input = None;
    for action in ok(r.next_actions(
        0,
        Some(OperationInput::Token {
            execution: context(0),
        }),
        None,
    )) {
        if let SchedulerActionOutcome::Executed { activation, .. } =
            ok(r.execute_embedding_scheduler_action(action))
        {
            input = Some(activation);
        }
    }
    let decision = RoutingDecision::new(vec![
        ExpertSelection::new(WeightGroupId::new(2), 0, 3., Some(0.75)),
        ExpertSelection::new(WeightGroupId::new(1), 1, 1., Some(0.25)),
    ]);
    for g in [1, 2] {
        for action in [
            SchedulerAction::EnsureHost {
                group: WeightGroupId::new(g),
                operation_index: 1,
                execution: context(0),
            },
            SchedulerAction::EnsureDevice {
                group: WeightGroupId::new(g),
                operation_index: 1,
                execution: context(0),
            },
        ] {
            ok(r.execute_scheduler_action(action));
        }
    }
    (d, r, input.expect("input"), decision)
}
pub(super) fn read(r: &Runtime<ReferenceDeviceMemory>, id: ActivationId) -> Vec<u8> {
    let a = r.activation_store().activation(id).expect("activation");
    ok(r.device_memory().read_allocation_bytes(
        a.allocations()[a.span().allocation_index()].allocation(),
        a.span().offset(),
        a.span().length(),
    ))
}
#[allow(
    dead_code,
    reason = "shared fixture entry point used by execution tests and runtime unit tests"
)]
pub(super) fn run(
    r: &mut Runtime<ReferenceDeviceMemory>,
    input: ActivationId,
    decision: RoutingDecision,
) -> Result<SchedulerActionOutcome, RuntimeError> {
    r.execute_expert_scheduler_action(
        SchedulerAction::ExecuteRouted {
            operation_index: 1,
            input: OperationInput::Activation {
                execution: context(1),
                activation: input,
            },
            decision,
        },
        &mut ExpertMeasurements::default(),
    )
}

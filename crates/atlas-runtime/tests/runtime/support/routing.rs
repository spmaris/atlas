use super::*;
pub(super) use atlas_testkit::ok;
pub(super) fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|v| v.to_le_bytes()).collect()
}
pub(super) fn context(position: u64) -> ExecutionContext {
    ExecutionContext::new(
        ExecutionTraceId::new(501),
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
) {
    fixture_top_k(capacity, faults, 3)
}
pub(super) fn fixture_top_k(
    capacity: u64,
    faults: ReferenceFaultPlan,
    top_k: usize,
) -> (
    tempfile::TempDir,
    Runtime<ReferenceDeviceMemory>,
    ActivationId,
) {
    fixture_with_host(capacity, 68, faults, top_k)
}
pub(super) fn fixture_with_host(
    capacity: u64,
    host_capacity: u64,
    faults: ReferenceFaultPlan,
    top_k: usize,
) -> (
    tempfile::TempDir,
    Runtime<ReferenceDeviceMemory>,
    ActivationId,
) {
    let dir = ok(tempfile::tempdir());
    let path = dir.path().join("routing.safetensors");
    let mut fields = vec![];
    let mut data = vec![];
    let mut tensors = vec![];
    let mut groups = vec![];
    let mut append = |name: String, shape: Vec<u64>, values: &[f32]| {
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
    let embedding = append("embedding".into(), vec![1, 2], &[2., 1.]);
    groups.push(WeightGroup::new(
        WeightGroupId::new(0),
        WeightGroupKind::Embedding,
        vec![WeightGroupMember::new(embedding, TensorRole::Weight)],
    ));
    let router = append("router".into(), vec![3, 2], &[1., 0., 0., 1., 2., 1.]);
    groups.push(WeightGroup::new(
        WeightGroupId::new(1),
        WeightGroupKind::Router { layer: 0 },
        vec![WeightGroupMember::new(router, TensorRole::Weight)],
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
                &[expert as f32 + 1.],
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
    let plan = ok(ModelPlan::new(
        "routing",
        tensors,
        groups,
        vec![
            Operation::new(OperationKind::Embedding, vec![WeightGroupId::new(0)]),
            Operation::with_routing(
                0,
                WeightGroupId::new(1),
                RoutingPlan::Dense(ok(DenseRoutingPlan::new(
                    2,
                    candidates.clone(),
                    top_k,
                    RoutingNormalization::None,
                ))),
            ),
            Operation::with_routed_weights(
                OperationKind::SparseExperts { layer: 0 },
                vec![],
                candidates,
                top_k,
            ),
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
        HostStoreCapacity::new(host_capacity),
        ok(RuntimeDeviceCapacity::new(
            DeviceStoreCapacity::new(capacity),
            ActivationStoreCapacity::new(20),
        )),
        ReferenceDeviceMemory::with_reported_capacity_and_fault_plan(capacity + 20, faults),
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
    for a in [
        SchedulerAction::EnsureHost {
            group: WeightGroupId::new(1),
            operation_index: 1,
            execution: context(0),
        },
        SchedulerAction::EnsureDevice {
            group: WeightGroupId::new(1),
            operation_index: 1,
            execution: context(0),
        },
    ] {
        ok(r.execute_scheduler_action(a));
    }
    (dir, r, input.expect("embedding"))
}
pub(super) fn warm(r: &mut Runtime<ReferenceDeviceMemory>, group: u64, device: bool) {
    let group = WeightGroupId::new(group);
    ok(r.execute_scheduler_action(SchedulerAction::EnsureHost {
        group,
        operation_index: 2,
        execution: context(0),
    }));
    if device {
        ok(r.execute_scheduler_action(SchedulerAction::EnsureDevice {
            group,
            operation_index: 2,
            execution: context(0),
        }));
    }
}
pub(super) fn input_preserved(r: &Runtime<ReferenceDeviceMemory>, input: ActivationId) {
    let a = r.activation_store().activation(input).expect("input");
    assert_eq!(
        ok(r.device_memory().read_allocation_bytes(
            a.allocations()[a.span().allocation_index()].allocation(),
            a.span().offset(),
            a.span().length()
        )),
        bytes(&[2., 1.])
    );
    assert_eq!(r.activation_store().resident_bytes(), 8);
    assert_eq!(r.activation_store().reserved_bytes(), 0);
}

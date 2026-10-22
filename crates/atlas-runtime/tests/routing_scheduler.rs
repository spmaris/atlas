use atlas_core::*;
use atlas_runtime::*;
fn ok<T, E: std::fmt::Debug>(r: Result<T, E>) -> T {
    match r {
        Ok(v) => v,
        Err(e) => panic!("{e:?}"),
    }
}
fn plan() -> ModelPlan {
    let mut tensors = vec![];
    let mut groups = vec![];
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
            let id = TensorId::new(expert * 3 + i as u64);
            tensors.push(TensorSpec::new(
                id,
                format!("t{}", id.value()),
                vec![1, 1],
                StoredDType::F32,
                None,
            ));
            members.push(WeightGroupMember::new(id, role));
        }
        groups.push(WeightGroup::new(
            WeightGroupId::new(expert),
            WeightGroupKind::Expert {
                layer: 0,
                expert: expert as u32,
            },
            members,
        ));
    }
    ok(ModelPlan::new(
        "scheduler",
        tensors,
        groups,
        vec![Operation::with_routed_weights(
            OperationKind::SparseExperts { layer: 0 },
            vec![],
            vec![
                WeightGroupId::new(0),
                WeightGroupId::new(1),
                WeightGroupId::new(2),
            ],
            3,
        )],
    ))
}
#[test]
fn selected_actions_preserve_rank_order_context_and_initial_mixed_sources() {
    let p = plan();
    let mut residency = ResidencyManager::new(p.weight_groups().map(WeightGroup::id));
    for id in [0, 1] {
        for t in [
            ResidencyTransition::BeginHostLoad,
            ResidencyTransition::CompleteHostLoad,
        ] {
            ok(residency.apply(WeightGroupId::new(id), t));
        }
    }
    for t in [
        ResidencyTransition::BeginDeviceTransfer,
        ResidencyTransition::CompleteDeviceTransfer,
        ResidencyTransition::BeginHostEviction,
        ResidencyTransition::CompleteHostEviction,
    ] {
        ok(residency.apply(WeightGroupId::new(0), t));
    }
    let context = ExecutionContext::new(
        ExecutionTraceId::new(7),
        TokenId::new(1),
        TokenPosition::new(3),
    );
    let decision = RoutingDecision::new(vec![
        ExpertSelection::new(WeightGroupId::new(2), 0, 8., None),
        ExpertSelection::new(WeightGroupId::new(0), 1, 7., None),
        ExpertSelection::new(WeightGroupId::new(1), 2, 6., None),
    ]);
    let actions = ok(Scheduler::next_actions(
        &p,
        0,
        &residency,
        Some(OperationInput::Activation {
            execution: context,
            activation: ActivationId::new(8),
        }),
        Some(&decision),
    ));
    assert_eq!(actions.len(), 4);
    for ((action, entry), source) in actions[..3].iter().zip(decision.selections()).zip([
        WeightSource::StorageLoad,
        WeightSource::DeviceResidentHit,
        WeightSource::HostResidentHit,
    ]) {
        assert!(
            matches!(action,SchedulerAction::PrepareSelectedGroup{selection,execution,initial_source,work,..}if *selection==entry&&*execution==context&&*initial_source==source&&*work==match source{WeightSource::DeviceResidentHit=>SelectedWeightWork::ValidateDeviceResident,WeightSource::HostResidentHit=>SelectedWeightWork::TransferHostToDevice,WeightSource::StorageLoad=>SelectedWeightWork::LoadAndTransfer})
        );
    }
    assert!(
        matches!(&actions[3],SchedulerAction::ExecuteRouted{decision:retained,..}if *retained==decision)
    );
}
#[test]
fn undeclared_normalization_and_unstable_ties_are_rejected_before_actions() {
    let p = plan();
    let residency = ResidencyManager::new(p.weight_groups().map(WeightGroup::id));
    let execution = ExecutionContext::new(
        ExecutionTraceId::new(1),
        TokenId::new(0),
        TokenPosition::new(0),
    );
    let input = Some(OperationInput::Activation {
        execution,
        activation: ActivationId::new(0),
    });
    for entries in [
        vec![ExpertSelection::new(WeightGroupId::new(0), 0, 3., Some(1.))],
        vec![
            ExpertSelection::new(WeightGroupId::new(2), 0, 1., None),
            ExpertSelection::new(WeightGroupId::new(0), 1, 1., None),
        ],
        vec![
            ExpertSelection::new(WeightGroupId::new(0), 0, 0., None),
            ExpertSelection::new(WeightGroupId::new(1), 1, 1., None),
        ],
    ] {
        assert!(matches!(
            Scheduler::next_actions(
                &p,
                0,
                &residency,
                input,
                Some(&RoutingDecision::new(entries))
            ),
            Err(SchedulerError::InvalidRoutingEvidence { operation: 0, .. })
        ));
    }
}

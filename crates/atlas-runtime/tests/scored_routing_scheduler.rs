use atlas_core::*;
use atlas_runtime::*;

fn ok<T, E: std::fmt::Debug>(r: Result<T, E>) -> T {
    match r {
        Ok(v) => v,
        Err(e) => panic!("{e:?}"),
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Kind {
    Dense,
    ScoredWithBias,
    ScoredWithoutBias,
    Hashed,
}

const ROUTER_GROUP: u64 = 50;

fn candidates() -> Vec<WeightGroupId> {
    (0..3).map(WeightGroupId::new).collect()
}

fn plan(kind: Kind) -> ModelPlan {
    let mut tensors = vec![TensorSpec::new(
        TensorId::new(1000),
        "router.weight",
        vec![3, 4],
        StoredDType::F32,
        None,
    )];
    let mut members = vec![WeightGroupMember::new(
        TensorId::new(1000),
        TensorRole::Weight,
    )];
    match kind {
        Kind::ScoredWithBias => {
            tensors.push(TensorSpec::new(
                TensorId::new(1001),
                "router.bias",
                vec![3],
                StoredDType::F32,
                None,
            ));
            members.push(WeightGroupMember::new(
                TensorId::new(1001),
                TensorRole::RouterSelectionBias,
            ));
        }
        Kind::Hashed => {
            tensors.push(TensorSpec::new(
                TensorId::new(1002),
                "router.table",
                vec![5, 2],
                StoredDType::I64,
                None,
            ));
            members.push(WeightGroupMember::new(
                TensorId::new(1002),
                TensorRole::RouterHashTable,
            ));
        }
        Kind::Dense | Kind::ScoredWithoutBias => {}
    }
    let mut groups = vec![WeightGroup::new(
        WeightGroupId::new(ROUTER_GROUP),
        WeightGroupKind::Router { layer: 0 },
        members,
    )];
    for e in 0..3_u64 {
        let mut expert_members = vec![];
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
                vec![4, 2]
            } else {
                vec![2, 4]
            };
            tensors.push(TensorSpec::new(
                id,
                format!("e{e}.{i}"),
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
    let routing = match kind {
        Kind::Dense => RoutingPlan::Dense(ok(DenseRoutingPlan::new(
            4,
            candidates(),
            2,
            RoutingNormalization::SelectedSoftmax,
        ))),
        Kind::ScoredWithBias | Kind::ScoredWithoutBias => {
            RoutingPlan::Scored(ok(ScoredRoutingPlan::new(
                4,
                candidates(),
                2,
                RoutingScore::Sigmoid,
                kind == Kind::ScoredWithBias,
                RoutingWeightNormalization::Sum,
                1.5,
            )))
        }
        Kind::Hashed => RoutingPlan::Hashed(ok(HashedRoutingPlan::new(
            4,
            candidates(),
            2,
            5,
            RoutingScore::Sigmoid,
            RoutingWeightNormalization::Sum,
            1.5,
        ))),
    };
    ok(ModelPlan::new(
        "scored-scheduler",
        tensors,
        groups,
        vec![
            Operation::with_routing(0, WeightGroupId::new(ROUTER_GROUP), routing),
            Operation::with_routed_weights(
                OperationKind::SparseExperts { layer: 0 },
                vec![],
                candidates(),
                2,
            )
            .with_expert_execution(ok(ExpertPlan::new(
                4,
                2,
                0.,
                RoutingWeightSource::Normalized,
                RoutingWeightPlacement::BeforeDown,
            ))),
        ],
    ))
}

fn execution() -> ExecutionContext {
    ExecutionContext::new(
        ExecutionTraceId::new(1),
        TokenId::new(0),
        TokenPosition::new(0),
    )
}
fn input() -> Option<OperationInput> {
    Some(OperationInput::Activation {
        execution: execution(),
        activation: ActivationId::new(0),
    })
}
fn expert_actions(
    p: &ModelPlan,
    decision: &RoutingDecision,
) -> Result<Vec<SchedulerAction>, SchedulerError> {
    let residency = ResidencyManager::new(p.weight_groups().map(WeightGroup::id));
    Scheduler::next_actions(p, 1, &residency, input(), Some(decision))
}
fn rejected(p: &ModelPlan, decision: RoutingDecision) {
    assert!(
        matches!(
            expert_actions(p, &decision),
            Err(SchedulerError::InvalidRoutingEvidence { operation: 1, .. })
        ),
        "{decision:?}"
    );
}
fn nudged(e: ExpertSelection, rank: usize) -> ExpertSelection {
    ExpertSelection::new(
        e.group(),
        rank,
        e.raw_score(),
        e.normalized_weight()
            .map(|w| f32::from_bits(w.to_bits() + 1)),
    )
    .with_selection_key(e.selection_key())
}

#[test]
fn hashed_decisions_in_table_order_are_accepted_even_when_scores_ascend() {
    let p = plan(Kind::Hashed);
    let RoutingPlan::Hashed(hashed) = p.operations()[0].routing().expect("routing").clone() else {
        panic!("hashed plan");
    };
    // The table row [0, 2] puts the lower-scoring expert first.
    let decision = ok(RoutingDecision::from_hashed(
        &hashed,
        TokenId::new(1),
        &[0., 0., 3.],
        &[0, 2],
    ));
    let s: Vec<_> = decision.selections().collect();
    assert!(
        s[0].raw_score() < s[1].raw_score(),
        "the decision is not in descending score order"
    );
    let actions = ok(expert_actions(&p, &decision));
    assert_eq!(
        actions.len(),
        3,
        "two preparations and the routed execution"
    );
    assert!(
        matches!(&actions[0], SchedulerAction::PrepareSelectedGroup { selection, .. } if selection.rank() == 0 && selection.group() == WeightGroupId::new(0))
    );
    rejected(&p, RoutingDecision::new(vec![s[0], nudged(s[1], 1)]));
    rejected(&p, RoutingDecision::new(vec![s[0]]));
    assert!(matches!(
        expert_actions(
            &p,
            &RoutingDecision::new(vec![
                s[0],
                ExpertSelection::new(s[0].group(), 1, s[1].raw_score(), s[1].normalized_weight()),
            ])
        ),
        Err(SchedulerError::DuplicateRoutedGroup { operation: 1, .. })
    ));
    rejected(
        &p,
        RoutingDecision::new(vec![
            ExpertSelection::new(s[0].group(), 0, s[0].raw_score(), None),
            ExpertSelection::new(s[1].group(), 1, s[1].raw_score(), None),
        ]),
    );
}

#[test]
fn scored_decisions_are_validated_by_the_biased_key_and_exact_weights() {
    let p = plan(Kind::ScoredWithBias);
    let RoutingPlan::Scored(scored) = p.operations()[0].routing().expect("routing").clone() else {
        panic!("scored plan");
    };
    // The bias lifts expert 2 above expert 0, whose raw score is higher.
    let decision = ok(RoutingDecision::from_scored(
        &scored,
        &[3., 0., 0.],
        Some(&[0., 0., 9.]),
    ));
    let s: Vec<_> = decision.selections().collect();
    assert_eq!(s[0].group(), WeightGroupId::new(2));
    assert!(s[0].raw_score() < s[1].raw_score());
    assert_eq!(ok(expert_actions(&p, &decision)).len(), 3);
    // Descending raw scores with ascending keys is no longer a valid selection.
    rejected(
        &p,
        RoutingDecision::new(vec![
            ExpertSelection::new(s[1].group(), 0, s[1].raw_score(), s[1].normalized_weight())
                .with_selection_key(s[1].selection_key()),
            ExpertSelection::new(s[0].group(), 1, s[0].raw_score(), s[0].normalized_weight())
                .with_selection_key(s[0].selection_key()),
        ]),
    );
    rejected(&p, RoutingDecision::new(vec![nudged(s[0], 0), s[1]]));
    // A decision without bias evidence cannot claim a key other than the score.
    let unbiased = plan(Kind::ScoredWithoutBias);
    let RoutingPlan::Scored(plain) = unbiased.operations()[0].routing().expect("r").clone() else {
        panic!("scored plan");
    };
    let good = ok(RoutingDecision::from_scored(&plain, &[3., 0., 1.], None));
    assert_eq!(ok(expert_actions(&unbiased, &good)).len(), 3);
    let g: Vec<_> = good.selections().collect();
    rejected(
        &unbiased,
        RoutingDecision::new(vec![g[0].with_selection_key(g[0].raw_score() + 1.), g[1]]),
    );
}

fn host_loads(p: &ModelPlan, host_resident: bool, device_resident: bool) -> Vec<SchedulerAction> {
    let mut residency = ResidencyManager::new(p.weight_groups().map(WeightGroup::id));
    let group = WeightGroupId::new(ROUTER_GROUP);
    if host_resident || device_resident {
        for t in [
            ResidencyTransition::BeginHostLoad,
            ResidencyTransition::CompleteHostLoad,
        ] {
            ok(residency.apply(group, t));
        }
    }
    if device_resident {
        for t in [
            ResidencyTransition::BeginDeviceTransfer,
            ResidencyTransition::CompleteDeviceTransfer,
        ] {
            ok(residency.apply(group, t));
        }
        if !host_resident {
            for t in [
                ResidencyTransition::BeginHostEviction,
                ResidencyTransition::CompleteHostEviction,
            ] {
                ok(residency.apply(group, t));
            }
        }
    }
    ok(Scheduler::next_actions(p, 0, &residency, input(), None))
}

fn kinds(actions: &[SchedulerAction]) -> Vec<&'static str> {
    actions
        .iter()
        .map(|a| match a {
            SchedulerAction::EnsureHost { .. } => "host",
            SchedulerAction::EnsureDevice { .. } => "device",
            SchedulerAction::Execute { .. } => "execute",
            _ => "other",
        })
        .collect()
}

#[test]
fn scored_and_hashed_routers_demand_their_host_copy_even_when_the_device_copy_is_resident() {
    for kind in [Kind::ScoredWithBias, Kind::Hashed] {
        let p = plan(kind);
        assert_eq!(
            kinds(&host_loads(&p, false, false)),
            ["host", "device", "execute"],
            "{kind:?}"
        );
        // Device resident, host copy evicted: selection data must come back.
        assert_eq!(
            kinds(&host_loads(&p, false, true)),
            ["host", "execute"],
            "{kind:?}"
        );
        // Both resident, or host-only resident: nothing extra.
        assert_eq!(kinds(&host_loads(&p, true, true)), ["execute"], "{kind:?}");
        assert_eq!(
            kinds(&host_loads(&p, true, false)),
            ["device", "execute"],
            "{kind:?}"
        );
    }
    // A scored router without a bias, and the dense router, never read the host.
    for kind in [Kind::ScoredWithoutBias, Kind::Dense] {
        let p = plan(kind);
        assert_eq!(
            kinds(&host_loads(&p, false, true)),
            ["execute"],
            "{kind:?} must not demand host data"
        );
    }
}

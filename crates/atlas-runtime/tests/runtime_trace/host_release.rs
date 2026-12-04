use atlas_backend_cpu::*;
use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_core::*;
use atlas_runtime::*;
use atlas_testkit::ok;
fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|v| v.to_le_bytes()).collect()
}
mod scored_fixtures {
    include!("../runtime/support/scored_routing.rs");
}
use crate::TEST_LOCK;
use scored_fixtures::*;

const CAPACITY: u64 = 160;

fn staged(variant: Variant, policy: WeightEvictionPolicy) -> Scored {
    let mut s = scored_fixture(variant, CAPACITY, ReferenceFaultPlan::new(), false);
    s.runtime = s.runtime.with_weight_eviction(policy);
    s
}

fn ensure(s: &mut Scored, group: WeightGroupId, device: bool) {
    let host = SchedulerAction::EnsureHost {
        group,
        operation_index: 1,
        execution: token_context(0),
    };
    let on_device = SchedulerAction::EnsureDevice {
        group,
        operation_index: 1,
        execution: token_context(0),
    };
    if !device {
        ok(s.runtime.execute_scheduler_action(host));
        return;
    }
    if s.runtime
        .residency_state(group)
        .is_some_and(|state| state.host() != TierState::Resident)
    {
        ok(s.runtime.execute_scheduler_action(host));
    }
    ok(s.runtime.execute_scheduler_action(on_device));
}

fn tiers(s: &Scored, group: WeightGroupId) -> (TierState, TierState) {
    let state = s.runtime.residency_state(group).expect("group");
    (state.host(), state.device())
}

fn router_actions(s: &Scored, token: u64) -> Vec<SchedulerAction> {
    ok(s.runtime.next_actions(
        1,
        Some(OperationInput::Activation {
            execution: token_context(token),
            activation: s.input,
        }),
        None,
    ))
}

fn loads_router(actions: &[SchedulerAction], group: WeightGroupId) -> bool {
    actions.iter().any(|a| {
        matches!(
            a,
            SchedulerAction::EnsureHost { group: g, .. }
                | SchedulerAction::EnsureDevice { group: g, .. } if *g == group
        )
    })
}

fn route(s: &mut Scored, token: u64) -> RoutingDecision {
    let action = SchedulerAction::Execute {
        operation_index: 1,
        input: OperationInput::Activation {
            execution: token_context(token),
            activation: s.input,
        },
    };
    let outcome = ok(s
        .runtime
        .execute_router_scheduler_action(action, &mut RoutingMeasurements::default()));
    match outcome {
        RouterActionOutcome::Routed(decision) => decision,
        other => panic!("unexpected {other:?}"),
    }
}

#[test]
fn lru_releases_the_host_copy_after_the_device_transfer_and_later_tokens_do_not_reload_it() {
    let _guard = ok(TEST_LOCK.lock());
    let mut s = staged(
        Variant::ScoredWithoutBias,
        WeightEvictionPolicy::LeastRecentlyUsed,
    );
    let group = s.router_group;
    ensure(&mut s, group, false);
    let held = s.runtime.host_store().resident_bytes();
    assert_eq!(tiers(&s, group), (TierState::Resident, TierState::Absent));
    ensure(&mut s, group, true);
    assert_eq!(tiers(&s, group), (TierState::Absent, TierState::Resident));
    assert!(s.runtime.host_store().group(group).is_none());
    assert_eq!(s.runtime.host_store().resident_bytes(), held - 24);
    assert_eq!(s.runtime.payload_pool_bytes(), 0);
    for token in 0..3 {
        assert!(!loads_router(&router_actions(&s, token), group));
        let decision = route(&mut s, token);
        let top = decision.selections().next().expect("selection");
        assert_eq!(top.raw_score().to_bits(), softplus_sqrt(5.0).to_bits());
    }
    assert_eq!(tiers(&s, group), (TierState::Absent, TierState::Resident));
}

#[test]
fn a_group_staged_before_the_policy_is_released_on_its_next_device_hit() {
    let _guard = ok(TEST_LOCK.lock());
    let mut s = staged(
        Variant::ScoredWithoutBias,
        WeightEvictionPolicy::LeastRecentlyUsed,
    );
    let embedding = WeightGroupId::new(0);
    assert_eq!(
        tiers(&s, embedding),
        (TierState::Resident, TierState::Resident)
    );
    ensure(&mut s, embedding, true);
    assert_eq!(
        tiers(&s, embedding),
        (TierState::Absent, TierState::Resident)
    );
    assert!(s.runtime.host_store().group(embedding).is_none());
    assert_eq!(s.runtime.payload_pool_bytes(), 0);
}

#[test]
fn a_restaged_group_reloads_from_the_checkpoint_and_is_released_again() {
    let _guard = ok(TEST_LOCK.lock());
    let mut s = staged(
        Variant::ScoredWithoutBias,
        WeightEvictionPolicy::LeastRecentlyUsed,
    );
    let group = s.router_group;
    ensure(&mut s, group, false);
    ensure(&mut s, group, true);
    ok(s.runtime.evict_device_group(group));
    assert_eq!(tiers(&s, group), (TierState::Absent, TierState::Absent));
    assert!(loads_router(&router_actions(&s, 0), group));
    ensure(&mut s, group, true);
    assert_eq!(tiers(&s, group), (TierState::Absent, TierState::Resident));
    let _ = route(&mut s, 1);
}

#[test]
fn a_router_whose_host_data_is_read_keeps_its_host_copy() {
    let _guard = ok(TEST_LOCK.lock());
    for variant in [Variant::ScoredWithBias, Variant::Hashed] {
        let mut s = staged(variant, WeightEvictionPolicy::LeastRecentlyUsed);
        let group = s.router_group;
        ensure(&mut s, group, false);
        ensure(&mut s, group, true);
        assert_eq!(
            tiers(&s, group),
            (TierState::Resident, TierState::Resident),
            "{variant:?}"
        );
        assert!(s.runtime.host_store().group(group).is_some());
        let _ = route(&mut s, 0);
        let _ = route(&mut s, 1);
    }
}

#[test]
fn the_refuse_policy_keeps_every_host_copy() {
    let _guard = ok(TEST_LOCK.lock());
    let mut s = staged(Variant::ScoredWithoutBias, WeightEvictionPolicy::Refuse);
    let group = s.router_group;
    ensure(&mut s, group, false);
    ensure(&mut s, group, true);
    ensure(&mut s, WeightGroupId::new(0), true);
    for id in [group, WeightGroupId::new(0)] {
        assert_eq!(tiers(&s, id), (TierState::Resident, TierState::Resident));
        assert!(s.runtime.host_store().group(id).is_some());
    }
    let _ = route(&mut s, 0);
}

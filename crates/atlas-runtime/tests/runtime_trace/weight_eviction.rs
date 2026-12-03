use atlas_backend_cpu::*;
use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_core::*;
use atlas_runtime::*;
mod fixtures {
    include!("../runtime/support/routing.rs");
}
use crate::TEST_LOCK;
use fixtures::*;

type Rt = Runtime<ReferenceDeviceMemory>;

fn lru(r: Rt) -> Rt {
    r.with_weight_eviction(WeightEvictionPolicy::LeastRecentlyUsed)
}

fn work_for(r: &Rt, group: WeightGroupId) -> SelectedWeightWork {
    let state = r.residency_state(group).expect("group");
    match (state.device(), state.host()) {
        (TierState::Resident, _) => SelectedWeightWork::ValidateDeviceResident,
        (_, TierState::Resident) => SelectedWeightWork::TransferHostToDevice,
        _ => SelectedWeightWork::LoadAndTransfer,
    }
}

fn resolve(r: &mut Rt, group: u64) -> WeightResolutionOutcome {
    let group = WeightGroupId::new(group);
    let work = work_for(r, group);
    r.resolve_selected_weights(
        2,
        context(1),
        0,
        ExpertSelection::new(group, 0, 1.0, None),
        work,
    )
}

fn device_resident(r: &Rt, group: u64) -> bool {
    r.residency_state(WeightGroupId::new(group))
        .is_some_and(|s| s.device() == TierState::Resident)
}

/// Embedding (8) and router (24) are resident; each expert group is 12 bytes.
const BASE: u64 = 32;

#[test]
fn lru_serves_many_changing_selections_within_one_expert_of_capacity() {
    let _guard = ok(TEST_LOCK.lock());
    let (_d, r, _input) = fixture(BASE + 12, ReferenceFaultPlan::new());
    let mut r = lru(r);
    let mut evictions = 0;
    for group in [2, 3, 4, 2, 4, 3, 3, 2] {
        let outcome = resolve(&mut r, group);
        ok(outcome.result);
        evictions += outcome.observation.measurements.device_evictions;
        assert!(device_resident(&r, group));
        assert!(r.device_store().resident_bytes() <= BASE + 12);
    }
    assert_eq!(evictions, 6);
    assert!(r.device_store().resident_bytes() <= BASE + 12);
}

#[test]
fn refuse_policy_keeps_the_original_capacity_error_and_evicts_nothing() {
    let _guard = ok(TEST_LOCK.lock());
    let (_d, mut r, _input) = fixture(BASE + 12, ReferenceFaultPlan::new());
    assert_eq!(r.weight_eviction_policy(), WeightEvictionPolicy::Refuse);
    ok(resolve(&mut r, 2).result);
    let refused = resolve(&mut r, 3);
    assert!(matches!(
        refused.result,
        Err(RuntimeError::InsufficientDeviceCapacity { group, required: 12, available: 0 })
            if group == WeightGroupId::new(3)
    ));
    assert_eq!(refused.observation.measurements.device_evictions, 0);
    assert!(device_resident(&r, 2));
}

#[test]
fn victims_are_least_recently_used_first() {
    let _guard = ok(TEST_LOCK.lock());
    let (_d, r, _input) = fixture(BASE + 24, ReferenceFaultPlan::new());
    let mut r = lru(r);
    ok(resolve(&mut r, 2).result);
    ok(resolve(&mut r, 3).result);
    ok(resolve(&mut r, 2).result);
    let outcome = resolve(&mut r, 4);
    ok(outcome.result);
    assert_eq!(outcome.observation.measurements.device_evictions, 1);
    assert!(device_resident(&r, 2));
    assert!(!device_resident(&r, 3));
    assert!(device_resident(&r, 4));
}

#[test]
fn recency_ties_break_by_ascending_group_id() {
    let _guard = ok(TEST_LOCK.lock());
    let (_d, mut r, _input) = fixture(BASE + 24, ReferenceFaultPlan::new());
    // Warmed before the policy is set, so neither group has a recency stamp.
    warm(&mut r, 3, true);
    warm(&mut r, 2, true);
    let mut r = lru(r);
    ok(resolve(&mut r, 4).result);
    assert!(!device_resident(&r, 2));
    assert!(device_resident(&r, 3));
    assert!(device_resident(&r, 4));
}

#[test]
fn a_group_larger_than_the_tier_is_refused_without_evicting() {
    let _guard = ok(TEST_LOCK.lock());
    let (_d, r, _input) = fixture(BASE + 8, ReferenceFaultPlan::new());
    let mut r = lru(r);
    let outcome = resolve(&mut r, 2);
    assert!(matches!(
        outcome.result,
        Err(RuntimeError::InsufficientDeviceCapacity { group, required: 12, available: 8 })
            if group == WeightGroupId::new(2)
    ));
    assert!(device_resident(&r, 1));
    assert_eq!(outcome.observation.measurements.device_evictions, 0);
}

#[test]
fn a_decision_larger_than_capacity_is_refused_and_evicts_none_of_its_groups() {
    let _guard = ok(TEST_LOCK.lock());
    let (_d, r, input) = fixture(55, ReferenceFaultPlan::new());
    let mut r = lru(r);
    warm(&mut r, 2, true);
    warm(&mut r, 3, false);
    let mut token = TokenExecution::new(context(1));
    let result = token.route_and_prepare(&mut r, 1, 2, input);
    assert!(matches!(
        result,
        Err(RuntimeError::InsufficientDeviceCapacity { group, required: 12, available: 11 })
            if group == WeightGroupId::new(3)
    ));
    // Resolution order puts the host-resident group 3 before the storage load
    // of group 4, so group 3 is the first group refused.
    // Group 2 belongs to the refused decision, so it is protected.
    assert!(device_resident(&r, 2));
    assert_eq!(token.finish().device_evictions, 0);
}

#[test]
fn a_router_decision_evicts_only_groups_outside_it() {
    let _guard = ok(TEST_LOCK.lock());
    let (_d, r, input) = fixture_top_k(BASE + 12, ReferenceFaultPlan::new(), 1);
    let mut r = lru(r);
    warm(&mut r, 2, true);
    let mut token = TokenExecution::new(context(1));
    let decision = ok(token.route_and_prepare(&mut r, 1, 2, input));
    assert_eq!(
        decision.selections().next().map(|s| s.group()),
        Some(WeightGroupId::new(4))
    );
    assert!(device_resident(&r, 4));
    assert!(!device_resident(&r, 2));
    assert_eq!(token.finish().device_evictions, 1);
    input_preserved(&r, input);
}

#[test]
fn a_failed_direct_eviction_release_propagates_and_quarantines() {
    let _guard = ok(TEST_LOCK.lock());
    let (_d, r, _input) = fixture(BASE + 12, ReferenceFaultPlan::new().fail_release_on_call(1));
    let mut r = lru(r);
    ok(resolve(&mut r, 2).result);
    let result = r.evict_device_group(WeightGroupId::new(2));
    assert!(matches!(
        result,
        Err(RuntimeError::DeviceRelease { group, .. }) if group == WeightGroupId::new(2)
    ));
    assert!(!device_resident(&r, 2));
    assert!(r.device_store().quarantined_bytes() > 0);
}

fn host_fixture(host: u64, top_k: usize) -> (tempfile::TempDir, Rt, ActivationId) {
    fixture_with_host(1000, host, ReferenceFaultPlan::new(), top_k)
}

fn host_resident(r: &Rt, group: u64) -> bool {
    r.residency_state(WeightGroupId::new(group))
        .is_some_and(|s| s.host() == TierState::Resident)
}

#[test]
fn host_lru_serves_many_changing_selections_within_one_expert_of_capacity() {
    let _guard = ok(TEST_LOCK.lock());
    let (_d, r, _input) = host_fixture(BASE + 12, 3);
    let mut r = lru(r);
    let mut evictions = 0;
    for group in [2, 3, 4, 2, 4, 3, 3, 2] {
        let outcome = resolve(&mut r, group);
        ok(outcome.result);
        evictions += outcome.observation.measurements.host_evictions;
        assert!(device_resident(&r, group));
        assert!(r.host_store().resident_bytes() <= BASE + 12);
    }
    // The device tier keeps every expert, so a later use is a device hit and
    // only the first load of groups 3 and 4 evicts a host copy.
    assert_eq!(evictions, 2);
}

#[test]
fn host_eviction_ignores_device_residency_and_takes_the_least_recently_used() {
    let _guard = ok(TEST_LOCK.lock());
    let (_d, r, _input) = host_fixture(BASE + 24, 3);
    let mut r = lru(r);
    // Group 3 is host-only and older; group 2 is also on the device and newer.
    warm(&mut r, 3, false);
    ok(resolve(&mut r, 2).result);
    let outcome = resolve(&mut r, 4);
    ok(outcome.result);
    assert_eq!(outcome.observation.measurements.host_evictions, 1);
    assert!(!host_resident(&r, 3));
    assert!(host_resident(&r, 2));
    assert!(device_resident(&r, 2));
    assert!(host_resident(&r, 4));
}

#[test]
fn a_device_evicted_group_with_a_recent_host_copy_is_not_reloaded_from_the_checkpoint() {
    let _guard = ok(TEST_LOCK.lock());
    let (_d, r, _input) = fixture_with_host(BASE + 12, BASE + 24, ReferenceFaultPlan::new(), 3);
    let mut r = lru(r);
    ok(resolve(&mut r, 2).result);
    ok(resolve(&mut r, 3).result);
    // Group 3 is on the device and newer than group 2. Admitting group 4
    // evicts the older host copy (2); the device tier then drops group 3.
    let loaded = resolve(&mut r, 4);
    ok(loaded.result);
    assert_eq!(loaded.observation.measurements.host_evictions, 1);
    assert!(!device_resident(&r, 3));
    assert!(host_resident(&r, 3));
    let again = resolve(&mut r, 3);
    ok(again.result);
    assert_eq!(again.observation.measurements.checkpoint_bytes, 0);
    assert_eq!(again.observation.measurements.checkpoint_bytes_attempted, 0);
    assert_eq!(
        again.observation.initial_source,
        WeightSource::HostResidentHit
    );
    assert!(device_resident(&r, 3));
}

#[test]
fn host_victims_are_least_recently_used_first_and_ties_break_by_id() {
    let _guard = ok(TEST_LOCK.lock());
    let (_d, r, _input) = host_fixture(BASE + 24, 3);
    let mut r = lru(r);
    warm(&mut r, 2, false);
    warm(&mut r, 3, false);
    warm(&mut r, 2, false);
    ok(resolve(&mut r, 4).result);
    assert!(host_resident(&r, 2));
    assert!(!host_resident(&r, 3));

    let (_d, mut r, _input) = host_fixture(BASE + 24, 3);
    warm(&mut r, 3, false);
    warm(&mut r, 2, false);
    let mut r = lru(r);
    ok(resolve(&mut r, 4).result);
    assert!(!host_resident(&r, 2));
    assert!(host_resident(&r, 3));
}

#[test]
fn host_required_groups_are_never_evicted_and_oversize_is_refused() {
    let _guard = ok(TEST_LOCK.lock());
    let (_d, r, _input) = host_fixture(BASE + 8, 3);
    let mut r = lru(r);
    let outcome = resolve(&mut r, 2);
    assert!(matches!(
        outcome.result,
        Err(RuntimeError::InsufficientHostCapacity { group, required: 12, available: 8 })
            if group == WeightGroupId::new(2)
    ));
    assert!(host_resident(&r, 1));
    assert_eq!(outcome.observation.measurements.host_evictions, 0);
}

#[test]
fn a_decision_larger_than_the_host_tier_is_refused_and_evicts_none_of_its_groups() {
    let _guard = ok(TEST_LOCK.lock());
    let (_d, r, input) = host_fixture(BASE + 24, 3);
    let mut r = lru(r);
    warm(&mut r, 2, true);
    warm(&mut r, 3, false);
    let mut token = TokenExecution::new(context(1));
    let result = token.route_and_prepare(&mut r, 1, 2, input);
    assert!(matches!(
        result,
        Err(RuntimeError::InsufficientHostCapacity { group, required: 12, .. })
            if group == WeightGroupId::new(4)
    ));
    assert!(host_resident(&r, 2) && host_resident(&r, 3));
    assert_eq!(token.finish().host_evictions, 0);
}

fn residents(r: &Rt, tier: fn(&Rt, u64) -> bool) -> Vec<u64> {
    (2..=4).filter(|group| tier(r, *group)).collect()
}

type Step = (u64, u64, u64, &'static [u64], &'static [u64]);

#[test]
fn a_long_interleaved_sequence_evicts_in_the_exact_recency_order() {
    let _guard = ok(TEST_LOCK.lock());
    let (_d, r, _input) = fixture_with_host(BASE + 12, BASE + 24, ReferenceFaultPlan::new(), 3);
    let mut r = lru(r);
    // (group, host evictions, device evictions, host-resident, device-resident)
    // after the step. Each successful tier preparation stamps the group with
    // the next clock value, so the stamps worked out by hand are noted per step.
    let steps: [Step; 10] = [
        // stamps 2:2
        (2, 0, 0, &[2], &[2]),
        // 2:2 3:4; the device drops 2 but its host copy stays
        (3, 0, 1, &[2, 3], &[3]),
        // 2:2 3:4 4:6; host victim 2 (oldest), device victim 3
        (4, 1, 1, &[3, 4], &[4]),
        // host hit; device victim 4; 3:7 4:6
        (3, 0, 1, &[3, 4], &[3]),
        // host victim 4 (6 < 7); device victim 3; 2:9
        (2, 1, 1, &[2, 3], &[2]),
        // host victim 3 (7 < 9); device victim 2; 4:11
        (4, 1, 1, &[2, 4], &[4]),
        // device hit only, 4:12
        (4, 0, 0, &[2, 4], &[4]),
        // host hit; device victim 4; 2:13
        (2, 0, 1, &[2, 4], &[2]),
        // host victim 4 (12 < 13); device victim 2; 3:15
        (3, 1, 1, &[2, 3], &[3]),
        // host victim 2 (13 < 15); device victim 3; 4:17
        (4, 1, 1, &[3, 4], &[4]),
    ];
    for (index, (group, host_evictions, device_evictions, host, device)) in
        steps.into_iter().enumerate()
    {
        let outcome = resolve(&mut r, group);
        ok(outcome.result);
        let measurements = outcome.observation.measurements;
        assert_eq!(measurements.host_evictions, host_evictions, "step {index}");
        assert_eq!(
            measurements.device_evictions, device_evictions,
            "step {index}"
        );
        assert_eq!(residents(&r, host_resident), host, "step {index}");
        assert_eq!(residents(&r, device_resident), device, "step {index}");
    }
}

#[test]
fn a_protected_group_is_skipped_even_when_it_is_the_least_recently_used() {
    let _guard = ok(TEST_LOCK.lock());
    let (_d, r, input) = host_fixture(BASE + 24, 2);
    let mut r = lru(r);
    warm(&mut r, 4, false);
    warm(&mut r, 3, false);
    let mut token = TokenExecution::new(context(1));
    let decision = ok(token.route_and_prepare(&mut r, 1, 2, input));
    let selected: Vec<u64> = decision.selections().map(|s| s.group().value()).collect();
    assert!(
        selected.contains(&4) && selected.contains(&2),
        "{selected:?}"
    );
    // Group 2 was refused; 4 belongs to the decision, so 3 is the victim.
    assert_eq!(residents(&r, host_resident), [2, 4]);
    assert_eq!(token.finish().host_evictions, 1);
}

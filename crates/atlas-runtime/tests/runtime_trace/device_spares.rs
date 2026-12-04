use atlas_backend::DeviceMemoryOperation;
use atlas_backend_cpu::{
    DeviceMemoryEvent, DeviceMemoryOutcome, ReferenceDeviceMemory, ReferenceFaultPlan,
    ReferenceMemoryProbe,
};
use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_core::{
    DenseRoutingPlan, ExecutionContext, ExecutionTraceId, ExpertSelection, ModelPlan, Operation,
    OperationKind, RoutingNormalization, RoutingPlan, StoredDType, TensorId, TensorRole,
    TensorSpec, TokenId, TokenPosition, WeightGroup, WeightGroupId, WeightGroupKind,
    WeightGroupMember,
};
use atlas_runtime::{
    ActivationStoreCapacity, DeviceStoreCapacity, HostStoreCapacity, Runtime,
    RuntimeDeviceCapacity, RuntimeError, SelectedWeightWork, WeightEvictionPolicy,
    WeightResolutionOutcome,
};
use atlas_testkit::ok;

use crate::TEST_LOCK;

type Rt = Runtime<ReferenceDeviceMemory>;

type Shape = [usize; 3];

const ROLES: [TensorRole; 3] = [
    TensorRole::ExpertGateWeight,
    TensorRole::ExpertUpWeight,
    TensorRole::ExpertDownWeight,
];

fn value(expert: usize, tensor: usize, element: usize) -> f32 {
    (expert * 100 + tensor * 10 + element + 1) as f32
}

fn expected_bytes(expert: usize, tensor: usize, elements: usize) -> Vec<u8> {
    (0..elements)
        .flat_map(|element| value(expert, tensor, element).to_le_bytes())
        .collect()
}

fn context() -> ExecutionContext {
    ExecutionContext::new(
        ExecutionTraceId::new(601),
        TokenId::new(0),
        TokenPosition::new(1),
    )
}

fn fixture(
    device_capacity: u64,
    shapes: &[Shape],
    faults: ReferenceFaultPlan,
    policy: WeightEvictionPolicy,
) -> (tempfile::TempDir, Rt, ReferenceMemoryProbe) {
    let dir = ok(tempfile::tempdir());
    let path = dir.path().join("spares.safetensors");
    let mut fields = vec![];
    let mut data: Vec<u8> = vec![];
    let mut tensors = vec![];
    let mut groups = vec![];
    let mut append = |name: String, shape: Vec<u64>, payload: Vec<u8>| {
        let start = data.len();
        data.extend(payload);
        fields.push(format!(
            "\"{name}\":{{\"dtype\":\"F32\",\"shape\":{shape:?},\"data_offsets\":[{start},{}]}}",
            data.len()
        ));
        let id = TensorId::from_name(&name);
        tensors.push(TensorSpec::new(id, name, shape, StoredDType::F32, None));
        id
    };
    let embedding = append("embedding".into(), vec![1, 2], expected_bytes(0, 0, 2));
    groups.push(WeightGroup::new(
        WeightGroupId::new(0),
        WeightGroupKind::Embedding,
        vec![WeightGroupMember::new(embedding, TensorRole::Weight)],
    ));
    let router = append(
        "router".into(),
        vec![shapes.len() as u64, 2],
        expected_bytes(1, 0, shapes.len() * 2),
    );
    groups.push(WeightGroup::new(
        WeightGroupId::new(1),
        WeightGroupKind::Router { layer: 0 },
        vec![WeightGroupMember::new(router, TensorRole::Weight)],
    ));
    let mut candidates = vec![];
    for (index, elements) in shapes.iter().enumerate() {
        let expert = index + 2;
        let mut members = vec![];
        for (tensor, elements) in elements.iter().enumerate() {
            let id = append(
                format!("expert{expert}.{tensor}"),
                vec![1, *elements as u64],
                expected_bytes(expert, tensor, *elements),
            );
            members.push(WeightGroupMember::new(id, ROLES[tensor]));
        }
        let id = WeightGroupId::new(expert as u64);
        groups.push(WeightGroup::new(
            id,
            WeightGroupKind::Expert {
                layer: 0,
                expert: index as u32,
            },
            members,
        ));
        candidates.push(id);
    }
    let plan = ok(ModelPlan::new(
        "spares",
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
                    1,
                    RoutingNormalization::None,
                ))),
            ),
            Operation::with_routed_weights(
                OperationKind::SparseExperts { layer: 0 },
                vec![],
                candidates,
                1,
            ),
        ],
    ));
    let header = format!("{{{}}}", fields.join(","));
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend(header.as_bytes());
    file.extend(data);
    ok(std::fs::write(&path, file));
    let memory =
        ReferenceDeviceMemory::with_reported_capacity_and_fault_plan(device_capacity + 20, faults);
    let probe = memory.probe();
    let runtime = ok(Runtime::new(
        plan,
        ok(CheckpointIndex::open(CheckpointSource::SingleFile(path))),
        HostStoreCapacity::new(1 << 20),
        ok(RuntimeDeviceCapacity::new(
            DeviceStoreCapacity::new(device_capacity),
            ActivationStoreCapacity::new(20),
        )),
        memory,
    ));
    (dir, runtime.with_weight_eviction(policy), probe)
}

fn lru_fixture(
    device_capacity: u64,
    shapes: &[Shape],
    faults: ReferenceFaultPlan,
) -> (tempfile::TempDir, Rt, ReferenceMemoryProbe) {
    fixture(
        device_capacity,
        shapes,
        faults,
        WeightEvictionPolicy::LeastRecentlyUsed,
    )
}

fn resolve(r: &mut Rt, group: u64) -> WeightResolutionOutcome {
    let group = WeightGroupId::new(group);
    let state = ok(r.residency_state(group).ok_or("group"));
    let work = if state.device() == atlas_runtime::TierState::Resident {
        SelectedWeightWork::ValidateDeviceResident
    } else {
        SelectedWeightWork::LoadAndTransfer
    };
    r.resolve_selected_weights(
        2,
        context(),
        0,
        ExpertSelection::new(group, 0, 1.0, None),
        work,
    )
}

fn events(probe: &ReferenceMemoryProbe) -> Vec<DeviceMemoryEvent> {
    ok(probe.events())
}

fn completed(events: &[DeviceMemoryEvent], operation: DeviceMemoryOperation) -> Vec<u64> {
    events
        .iter()
        .filter(|e| e.operation() == operation && e.outcome() == DeviceMemoryOutcome::Completed)
        .map(DeviceMemoryEvent::byte_len)
        .collect()
}

fn peak_live_bytes(events: &[DeviceMemoryEvent]) -> u64 {
    let mut live = 0_u64;
    let mut peak = 0_u64;
    for event in events {
        if event.outcome() != DeviceMemoryOutcome::Completed {
            continue;
        }
        match event.operation() {
            DeviceMemoryOperation::Allocate => live += event.byte_len(),
            DeviceMemoryOperation::Release => live -= event.byte_len(),
            _ => {}
        }
        peak = peak.max(live);
    }
    peak
}

fn live_bytes(events: &[DeviceMemoryEvent]) -> u64 {
    let allocated: u64 = completed(events, DeviceMemoryOperation::Allocate)
        .iter()
        .sum();
    let released: u64 = completed(events, DeviceMemoryOperation::Release)
        .iter()
        .sum();
    allocated - released
}

#[test]
fn lru_swap_reuses_the_victims_allocations_without_backend_calls() {
    let _guard = ok(TEST_LOCK.lock());
    let (_d, mut r, probe) = lru_fixture(
        24,
        &[[1, 1, 1], [1, 1, 1], [1, 1, 1]],
        ReferenceFaultPlan::new(),
    );
    ok(resolve(&mut r, 2).result);
    ok(resolve(&mut r, 3).result);
    let victim_serials: Vec<u64> = ok(r.device_store().group(WeightGroupId::new(2)).ok_or("g2"))
        .allocations()
        .iter()
        .map(|a| a.allocation().serial().value())
        .collect();
    let before = events(&probe).len();
    let outcome = resolve(&mut r, 4);
    ok(outcome.result);
    assert_eq!(outcome.observation.measurements.device_evictions, 1);
    let after = events(&probe);
    let step = &after[before..];
    assert!(
        step.iter().all(|e| !matches!(
            e.operation(),
            DeviceMemoryOperation::Allocate | DeviceMemoryOperation::Release
        )),
        "backend allocated or released during a swap: {step:?}"
    );
    let adopted: Vec<u64> = ok(r.device_store().group(WeightGroupId::new(4)).ok_or("g4"))
        .allocations()
        .iter()
        .map(|a| a.allocation().serial().value())
        .collect();
    assert_eq!(adopted, victim_serials);
    assert_eq!(r.device_store().resident_bytes(), 24);
}

#[test]
fn a_reused_allocation_holds_exactly_the_new_groups_checkpoint_bytes() {
    let _guard = ok(TEST_LOCK.lock());
    let (_d, mut r, _probe) = lru_fixture(
        24,
        &[[2, 2, 2], [2, 2, 2], [2, 2, 2]],
        ReferenceFaultPlan::new(),
    );
    ok(resolve(&mut r, 2).result);
    ok(resolve(&mut r, 3).result);
    ok(resolve(&mut r, 4).result);
    let group = ok(r.device_store().group(WeightGroupId::new(4)).ok_or("g4"));
    for tensor in 0..3 {
        let id = TensorId::from_name(&format!("expert4.{tensor}"));
        let buffer = ok(group.tensor(id).ok_or("tensor"));
        let span = buffer.span();
        let allocation = &group.allocations()[span.allocation_index()];
        let read = ok(r.device_memory().read_allocation_bytes(
            allocation.allocation(),
            span.offset(),
            span.length(),
        ));
        assert_eq!(read, expected_bytes(4, tensor, 2), "tensor {tensor}");
    }
}

#[test]
fn a_size_mismatch_releases_every_spare_before_allocating() {
    let _guard = ok(TEST_LOCK.lock());
    // Groups 2 and 3 hold 4-byte tensors; group 4 needs 8-byte tensors.
    let (_d, mut r, probe) = lru_fixture(
        24,
        &[[1, 1, 1], [1, 1, 1], [2, 2, 2]],
        ReferenceFaultPlan::new(),
    );
    ok(resolve(&mut r, 2).result);
    ok(resolve(&mut r, 3).result);
    let before = events(&probe).len();
    let outcome = resolve(&mut r, 4);
    ok(outcome.result);
    assert_eq!(outcome.observation.measurements.device_evictions, 2);
    let after = events(&probe);
    let step = &after[before..];
    let operations: Vec<DeviceMemoryOperation> = step
        .iter()
        .map(DeviceMemoryEvent::operation)
        .filter(|op| {
            matches!(
                op,
                DeviceMemoryOperation::Allocate | DeviceMemoryOperation::Release
            )
        })
        .collect();
    let mut expected = vec![DeviceMemoryOperation::Release; 6];
    expected.extend([DeviceMemoryOperation::Allocate; 3]);
    assert_eq!(operations, expected);
    assert!(
        peak_live_bytes(&after) <= 24,
        "peak {}",
        peak_live_bytes(&after)
    );
    assert_eq!(live_bytes(&after), 24);
}

#[test]
fn spares_beyond_two_groups_are_released_when_handed_over() {
    let _guard = ok(TEST_LOCK.lock());
    // Group 5 needs 36 of 36 bytes, so it evicts all of groups 2, 3 and 4.
    let (_d, mut r, probe) = lru_fixture(
        36,
        &[[1, 1, 1], [1, 1, 1], [1, 1, 1], [1, 1, 7]],
        ReferenceFaultPlan::new(),
    );
    for group in [2, 3, 4] {
        ok(resolve(&mut r, group).result);
    }
    let before = events(&probe).len();
    let outcome = resolve(&mut r, 5);
    ok(outcome.result);
    assert_eq!(outcome.observation.measurements.device_evictions, 3);
    let after = events(&probe);
    let step = &after[before..];
    // Three victims hand over nine allocations; three beyond the bound of two
    // groups are released before the new group's first tensor is uploaded.
    let first_upload = step
        .iter()
        .position(|e| e.operation() == DeviceMemoryOperation::PopulateFromHost);
    let released_first = step[..first_upload.unwrap_or(step.len())]
        .iter()
        .filter(|e| e.operation() == DeviceMemoryOperation::Release)
        .count();
    assert_eq!(released_first, 3);
    assert!(
        peak_live_bytes(&after) <= 36,
        "peak {}",
        peak_live_bytes(&after)
    );
}

#[test]
fn dropping_the_runtime_releases_spares() {
    let _guard = ok(TEST_LOCK.lock());
    let (_d, mut r, probe) = lru_fixture(
        24,
        &[[1, 1, 1], [1, 1, 1], [1, 1, 1]],
        ReferenceFaultPlan::new().fail_populate_on_call(7),
    );
    ok(resolve(&mut r, 2).result);
    ok(resolve(&mut r, 3).result);
    assert!(resolve(&mut r, 4).result.is_err());
    assert_eq!(live_bytes(&events(&probe)), 12 + 8);
    drop(r);
    let after = events(&probe);
    assert_eq!(live_bytes(&after), 0);
    assert_eq!(completed(&after, DeviceMemoryOperation::Allocate).len(), 6);
    assert_eq!(completed(&after, DeviceMemoryOperation::Release).len(), 6);
}

#[test]
fn a_failed_spare_release_quarantines_its_bytes() {
    let _guard = ok(TEST_LOCK.lock());
    // Group 4 takes two 4-byte spares, finds none of 8 bytes, and releases the
    // remaining four spares first; the first of those releases fails.
    let (_d, mut r, probe) = lru_fixture(
        24,
        &[[1, 1, 1], [1, 1, 1], [1, 1, 2]],
        ReferenceFaultPlan::new().fail_release_on_call(1),
    );
    ok(resolve(&mut r, 2).result);
    ok(resolve(&mut r, 3).result);
    assert_eq!(r.device_store().quarantined_bytes(), 0);
    let outcome = resolve(&mut r, 4);
    match outcome.result {
        Err(RuntimeError::DeviceRelease { group, .. }) => assert_eq!(group.value(), 4),
        other => panic!("expected a release failure, got {other:?}"),
    }
    assert_eq!(r.device_store().quarantined_bytes(), 4);
    assert_eq!(r.device_store().resident_bytes(), 0);
    assert_eq!(live_bytes(&events(&probe)), 0);
}

#[test]
fn a_failed_excess_release_at_hand_over_propagates_and_quarantines() {
    let _guard = ok(TEST_LOCK.lock());
    // Group 5 evicts groups 2, 3 and 4. Handing over group 4's allocations
    // leaves nine spares, three beyond the bound; the first release fails.
    let (_d, mut r, _probe) = lru_fixture(
        36,
        &[[1, 1, 1], [1, 1, 1], [1, 1, 1], [1, 1, 7]],
        ReferenceFaultPlan::new().fail_release_on_call(1),
    );
    for group in [2, 3, 4] {
        ok(resolve(&mut r, group).result);
    }
    assert_eq!(r.device_store().quarantined_bytes(), 0);
    let outcome = resolve(&mut r, 5);
    match outcome.result {
        Err(RuntimeError::DeviceRelease { group, .. }) => assert_eq!(group.value(), 4),
        other => panic!("expected a release failure, got {other:?}"),
    }
    assert_eq!(r.device_store().quarantined_bytes(), 4);
    assert!(r.device_store().group(WeightGroupId::new(5)).is_none());
}

#[test]
fn refuse_policy_never_evicts_and_never_holds_spares() {
    let _guard = ok(TEST_LOCK.lock());
    let (_d, mut r, probe) = fixture(
        24,
        &[[1, 1, 1], [1, 1, 1], [1, 1, 1]],
        ReferenceFaultPlan::new(),
        WeightEvictionPolicy::Refuse,
    );
    ok(resolve(&mut r, 2).result);
    ok(resolve(&mut r, 3).result);
    let before = events(&probe).len();
    let outcome = resolve(&mut r, 4);
    assert!(matches!(
        outcome.result,
        Err(RuntimeError::InsufficientDeviceCapacity { .. })
    ));
    assert_eq!(events(&probe).len(), before);
    assert_eq!(r.device_store().resident_bytes(), 24);
}

#[test]
fn a_direct_device_eviction_still_releases_every_allocation() {
    let _guard = ok(TEST_LOCK.lock());
    let (_d, mut r, probe) = lru_fixture(
        24,
        &[[1, 1, 1], [1, 1, 1], [1, 1, 1]],
        ReferenceFaultPlan::new(),
    );
    ok(resolve(&mut r, 2).result);
    let before = events(&probe).len();
    ok(r.evict_device_group(WeightGroupId::new(2)));
    let step = events(&probe)[before..].to_vec();
    assert_eq!(completed(&step, DeviceMemoryOperation::Release), [4, 4, 4]);
    assert_eq!(live_bytes(&events(&probe)), 0);
    let before = events(&probe).len();
    ok(resolve(&mut r, 3).result);
    let step = events(&probe)[before..].to_vec();
    assert_eq!(completed(&step, DeviceMemoryOperation::Allocate).len(), 3);
}

#[test]
fn a_refusal_that_victims_cannot_cure_evicts_none_of_them() {
    let _guard = ok(TEST_LOCK.lock());
    // Groups 2, 3 and 4 are 12 bytes; group 5 is 40 bytes, the whole tier.
    // A failed release of group 4 withholds 4 bytes, so even evicting both
    // remaining groups (24 bytes) cannot make room for group 5.
    let (_d, mut r, _probe) = lru_fixture(
        40,
        &[[1, 1, 1], [1, 1, 1], [1, 1, 1], [1, 1, 8]],
        ReferenceFaultPlan::new().fail_release_on_call(1),
    );
    for group in [2, 3, 4] {
        ok(resolve(&mut r, group).result);
    }
    assert!(r.evict_device_group(WeightGroupId::new(4)).is_err());
    assert_eq!(r.device_store().quarantined_bytes(), 4);
    let outcome = resolve(&mut r, 5);
    assert!(matches!(
        outcome.result,
        Err(RuntimeError::InsufficientDeviceCapacity { group, required: 40, .. })
            if group == WeightGroupId::new(5)
    ));
    assert_eq!(outcome.observation.measurements.device_evictions, 0);
    for group in [2, 3] {
        let state = ok(r.residency_state(WeightGroupId::new(group)).ok_or("group"));
        assert_eq!(
            state.device(),
            atlas_runtime::TierState::Resident,
            "{group}"
        );
    }
    assert_eq!(r.device_store().resident_bytes(), 24);
}

#[test]
fn held_spares_are_counted_against_capacity() {
    let _guard = ok(TEST_LOCK.lock());
    // Group 2 is 12 bytes and groups 3 and 4 are 40. Loading group 4 evicts
    // both 2 and 3; group 4 reuses one 4-byte spare of group 2 and the 4- and
    // 32-byte spares of group 3, so 12 bytes of spares stay held.
    let (_d, mut r, probe) = lru_fixture(
        52,
        &[[1, 1, 1], [1, 1, 8], [1, 1, 8]],
        ReferenceFaultPlan::new(),
    );
    ok(resolve(&mut r, 2).result);
    ok(resolve(&mut r, 3).result);
    let outcome = resolve(&mut r, 4);
    ok(outcome.result);
    assert_eq!(outcome.observation.measurements.device_evictions, 2);
    let store = r.device_store();
    assert_eq!(store.resident_bytes(), 40);
    let live = live_bytes(&events(&probe));
    assert_eq!(live, 52);
    assert_eq!(store.available_bytes(), store.capacity().bytes() - live);
}

#[test]
fn a_load_that_reuses_held_spares_is_not_refused_for_their_bytes() {
    let _guard = ok(TEST_LOCK.lock());
    // As above, then group 2 returns. The tier is full of resident and spare
    // bytes, but group 2 fits in its own spares: it is admitted without an
    // eviction and without a backend allocation.
    let (_d, mut r, probe) = lru_fixture(
        52,
        &[[1, 1, 1], [1, 1, 8], [1, 1, 8]],
        ReferenceFaultPlan::new(),
    );
    for group in [2, 3, 4] {
        ok(resolve(&mut r, group).result);
    }
    let before = events(&probe).len();
    let outcome = r.resolve_selected_weights(
        2,
        context(),
        0,
        ExpertSelection::new(WeightGroupId::new(2), 0, 1.0, None),
        SelectedWeightWork::TransferHostToDevice,
    );
    ok(outcome.result);
    assert_eq!(outcome.observation.measurements.device_evictions, 0);
    let step = events(&probe)[before..].to_vec();
    assert!(completed(&step, DeviceMemoryOperation::Allocate).is_empty());
    assert!(completed(&step, DeviceMemoryOperation::Release).is_empty());
    assert_eq!(r.device_store().resident_bytes(), 52);
    assert_eq!(r.device_store().available_bytes(), 0);
}

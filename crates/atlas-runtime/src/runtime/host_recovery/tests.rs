//! Which failed tiers a new request recovers, and that the record of failed
//! host loads follows every way into and out of that state.

use atlas_backend_cpu::ReferenceDeviceMemory;
use atlas_checkpoint::CheckpointSource;
use atlas_core::{TensorSpec, WeightGroup, WeightGroupKind, WeightGroupMember};
use atlas_testkit::ok;

use super::*;
use crate::{ResidencyTier, TierFailure};

/// A runtime of `groups` one-byte groups with identifiers from zero, and its
/// checkpoint file.
fn runtime(groups: u64) -> (tempfile::TempDir, Runtime<ReferenceDeviceMemory>) {
    let directory = ok(tempfile::tempdir());
    let path = directory.path().join("weights.safetensors");
    let (mut header, mut tensors, mut members) = (Vec::new(), Vec::new(), Vec::new());
    for index in 0..groups {
        let (name, end) = (format!("weight{index}"), index + 1);
        header.push(format!(
            r#""{name}":{{"dtype":"U8","shape":[1],"data_offsets":[{index},{end}]}}"#
        ));
        let tensor = TensorId::from_name(&name);
        tensors.push(TensorSpec::new(
            tensor,
            name,
            vec![1],
            StoredDType::U8,
            None,
        ));
        members.push(WeightGroup::new(
            WeightGroupId::new(index),
            WeightGroupKind::Embedding,
            vec![WeightGroupMember::new(tensor, TensorRole::Weight)],
        ));
    }
    let header = format!("{{{}}}", header.join(","));
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header.as_bytes());
    bytes.extend((0..groups).map(|_| 7_u8));
    ok(std::fs::write(&path, bytes));
    let checkpoint = ok(CheckpointIndex::open(CheckpointSource::SingleFile(path)));
    let plan = ok(ModelPlan::new("recovery", tensors, members, Vec::new()));
    let capacity = ok(RuntimeDeviceCapacity::new(
        DeviceStoreCapacity::new(0),
        ActivationStoreCapacity::new(1024),
    ));
    let runtime = ok(Runtime::new(
        plan,
        checkpoint,
        HostStoreCapacity::new(groups),
        capacity,
        ReferenceDeviceMemory::with_reported_capacity(1 << 20),
    ));
    (directory, runtime)
}

fn apply(
    runtime: &mut Runtime<ReferenceDeviceMemory>,
    group: u64,
    transitions: &[ResidencyTransition],
) {
    for &transition in transitions {
        ok(runtime
            .weights
            .residency
            .apply(WeightGroupId::new(group), transition));
    }
}

fn state(runtime: &Runtime<ReferenceDeviceMemory>, group: u64) -> (TierState, TierState) {
    let state = ok(runtime
        .residency_state(WeightGroupId::new(group))
        .ok_or("unknown group"));
    (state.host(), state.device())
}

fn host(kind: FailureKind) -> TierState {
    TierState::Failed(TierFailure::new(ResidencyTier::Host, kind))
}

fn device(kind: FailureKind) -> TierState {
    TierState::Failed(TierFailure::new(ResidencyTier::Device, kind))
}

const FAILED_LOAD: [ResidencyTransition; 2] = [
    ResidencyTransition::BeginHostLoad,
    ResidencyTransition::FailHost(FailureKind::Load),
];

const LOADED: [ResidencyTransition; 2] = [
    ResidencyTransition::BeginHostLoad,
    ResidencyTransition::CompleteHostLoad,
];

#[test]
fn only_failed_host_loads_get_a_new_attempt() {
    use ResidencyTransition as To;

    let (_directory, mut runtime) = runtime(5);
    apply(&mut runtime, 0, &FAILED_LOAD);
    apply(&mut runtime, 1, &LOADED);
    let eviction = [To::BeginHostEviction, To::FailHost(FailureKind::Eviction)];
    apply(&mut runtime, 1, &eviction);
    apply(&mut runtime, 2, &LOADED);
    let transfer = [
        To::BeginDeviceTransfer,
        To::FailDevice(FailureKind::Transfer),
    ];
    apply(&mut runtime, 2, &transfer);
    apply(&mut runtime, 3, &LOADED);
    let release = [
        To::BeginDeviceTransfer,
        To::CompleteDeviceTransfer,
        To::BeginDeviceEviction,
        To::FailDevice(FailureKind::Eviction),
    ];
    apply(&mut runtime, 3, &release);
    apply(&mut runtime, 4, &FAILED_LOAD);

    assert_eq!(ok(runtime.recover_failed_host_loads()), 2);
    let resident = TierState::Resident;
    let absent = TierState::Absent;
    assert_eq!(state(&runtime, 0), (absent, absent));
    assert_eq!(
        state(&runtime, 1),
        (host(FailureKind::Eviction), TierState::Absent)
    );
    assert_eq!(
        state(&runtime, 2),
        (resident, device(FailureKind::Transfer))
    );
    assert_eq!(
        state(&runtime, 3),
        (resident, device(FailureKind::Eviction))
    );
    assert_eq!(state(&runtime, 4), (absent, absent));
    assert_eq!(ok(runtime.recover_failed_host_loads()), 0);
}

#[test]
fn the_record_of_failed_loads_follows_the_state() {
    let (_directory, mut runtime) = runtime(1);
    let group = WeightGroupId::new(0);
    assert_eq!(ok(runtime.recover_failed_host_loads()), 0);
    // Entered, left by the explicit recovery: nothing is left to recover.
    apply(&mut runtime, 0, &FAILED_LOAD);
    ok(runtime.recover_host_group(group));
    assert_eq!(ok(runtime.recover_failed_host_loads()), 0);
    // Entered again, and left by the record.
    for _ in 0..2 {
        apply(&mut runtime, 0, &FAILED_LOAD);
        // Nothing below a request retries: the load still refuses.
        let load = runtime.execute_scheduler_action(SchedulerAction::EnsureHost {
            group,
            operation_index: 0,
            execution: atlas_core::ExecutionContext::new(
                atlas_core::ExecutionTraceId::new(1),
                atlas_core::TokenId::new(0),
                atlas_core::TokenPosition::new(0),
            ),
        });
        assert!(
            matches!(load, Err(RuntimeError::HostStateNotReady { .. })),
            "{load:?}"
        );
        assert_eq!(ok(runtime.recover_failed_host_loads()), 1);
        assert_eq!(state(&runtime, 0), (TierState::Absent, TierState::Absent));
        assert_eq!(ok(runtime.recover_failed_host_loads()), 0);
    }
}

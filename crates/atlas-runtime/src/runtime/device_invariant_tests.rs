use atlas_backend::DeviceMemoryOperation;
use atlas_backend_cpu::{
    DeviceMemoryOutcome, ReferenceDeviceMemory, ReferenceFaultPlan, ReferenceMemoryProbe,
    ReleaseKind,
};
use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_core::{
    ModelPlan, StoredDType, TensorId, TensorRole, TensorSpec, WeightGroup, WeightGroupId,
    WeightGroupKind, WeightGroupMember,
};
use std::fs;

use super::*;
use crate::{DeviceStoreCapacity, HostStoreCapacity, SchedulerAction};

use atlas_testkit::ok as require_ok;

fn runtime_device_capacity(weights: u64) -> RuntimeDeviceCapacity {
    require_ok(RuntimeDeviceCapacity::new(
        DeviceStoreCapacity::new(weights),
        ActivationStoreCapacity::new(0),
    ))
}

/// Every completed release, in order, with how it was performed.
///
/// Counting the kind matters: a `Drop` fallback also completes a release,
/// so a test that only counted releases would not notice the disappearance
/// of explicit cleanup.
fn explicit_release_kinds(probe: &ReferenceMemoryProbe) -> Vec<ReleaseKind> {
    let events = require_ok(probe.events());
    events
        .iter()
        .filter(|event| {
            event.operation() == DeviceMemoryOperation::Release
                && event.outcome() == DeviceMemoryOutcome::Completed
        })
        .filter_map(atlas_backend_cpu::DeviceMemoryEvent::release_kind)
        .collect()
}

fn runtime_fixture(group: WeightGroupId) -> (tempfile::TempDir, Runtime<ReferenceDeviceMemory>) {
    faulted_runtime_fixture(group, ReferenceFaultPlan::new())
}

fn faulted_runtime_fixture(
    group: WeightGroupId,
    faults: ReferenceFaultPlan,
) -> (tempfile::TempDir, Runtime<ReferenceDeviceMemory>) {
    let directory = require_ok(tempfile::tempdir());
    let path = directory.path().join("one.safetensors");
    let header = br#"{"weight":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#;
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header);
    bytes.push(7);
    require_ok(fs::write(&path, bytes));
    let checkpoint = require_ok(CheckpointIndex::open(CheckpointSource::SingleFile(path)));
    let tensor = TensorId::from_name("weight");
    let plan = require_ok(ModelPlan::new(
        "device-invariants",
        vec![TensorSpec::new(
            tensor,
            "weight",
            vec![1],
            StoredDType::U8,
            None,
        )],
        vec![WeightGroup::new(
            group,
            WeightGroupKind::Embedding,
            vec![WeightGroupMember::new(tensor, TensorRole::Weight)],
        )],
        Vec::new(),
    ));
    let runtime = require_ok(Runtime::new(
        plan,
        checkpoint,
        HostStoreCapacity::new(1),
        runtime_device_capacity(1),
        ReferenceDeviceMemory::with_reported_capacity_and_fault_plan(1, faults),
    ));
    (directory, runtime)
}

#[test]
fn ensure_device_detects_device_store_residency_disagreement_both_directions() {
    let group = WeightGroupId::new(70);
    let (_directory, mut runtime) = runtime_fixture(group);
    require_ok(
        runtime.execute_scheduler_action(SchedulerAction::EnsureHost {
            group,
            operation_index: 0,
            execution: atlas_core::ExecutionContext::new(
                atlas_core::ExecutionTraceId::new(1),
                atlas_core::TokenId::new(0),
                atlas_core::TokenPosition::new(0),
            ),
        }),
    );

    require_ok(
        runtime
            .weights
            .residency
            .apply(group, ResidencyTransition::BeginDeviceTransfer),
    );
    require_ok(
        runtime
            .weights
            .residency
            .apply(group, ResidencyTransition::CompleteDeviceTransfer),
    );
    assert!(matches!(
        runtime.execute_scheduler_action(SchedulerAction::EnsureDevice { group, operation_index: 0, execution: atlas_core::ExecutionContext::new(atlas_core::ExecutionTraceId::new(1), atlas_core::TokenId::new(0), atlas_core::TokenPosition::new(0)) }),
        Err(RuntimeError::DeviceStoreResidencyMismatch {
            group: failed,
            device: TierState::Resident,
            store_present: false,
        }) if failed == group
    ));

    let group = WeightGroupId::new(71);
    let (_directory, mut runtime) = runtime_fixture(group);
    require_ok(
        runtime.execute_scheduler_action(SchedulerAction::EnsureHost {
            group,
            operation_index: 0,
            execution: atlas_core::ExecutionContext::new(
                atlas_core::ExecutionTraceId::new(1),
                atlas_core::TokenId::new(0),
                atlas_core::TokenPosition::new(0),
            ),
        }),
    );
    require_ok(
        runtime.execute_scheduler_action(SchedulerAction::EnsureDevice {
            group,
            operation_index: 0,
            execution: atlas_core::ExecutionContext::new(
                atlas_core::ExecutionTraceId::new(1),
                atlas_core::TokenId::new(0),
                atlas_core::TokenPosition::new(0),
            ),
        }),
    );
    require_ok(
        runtime
            .weights
            .residency
            .apply(group, ResidencyTransition::BeginDeviceEviction),
    );
    require_ok(
        runtime
            .weights
            .residency
            .apply(group, ResidencyTransition::CompleteDeviceEviction),
    );
    assert!(matches!(
        runtime.execute_scheduler_action(SchedulerAction::EnsureDevice { group, operation_index: 0, execution: atlas_core::ExecutionContext::new(atlas_core::ExecutionTraceId::new(1), atlas_core::TokenId::new(0), atlas_core::TokenPosition::new(0)) }),
        Err(RuntimeError::DeviceStoreResidencyMismatch {
            group: failed,
            device: TierState::Absent,
            store_present: true,
        }) if failed == group
    ));
}

#[test]
fn ensure_device_detects_host_store_residency_disagreement_both_directions() {
    let group = WeightGroupId::new(72);
    let (_directory, mut runtime) = runtime_fixture(group);
    require_ok(
        runtime
            .weights
            .residency
            .apply(group, ResidencyTransition::BeginHostLoad),
    );
    require_ok(
        runtime
            .weights
            .residency
            .apply(group, ResidencyTransition::CompleteHostLoad),
    );
    assert!(matches!(
        runtime.execute_scheduler_action(SchedulerAction::EnsureDevice { group, operation_index: 0, execution: atlas_core::ExecutionContext::new(atlas_core::ExecutionTraceId::new(1), atlas_core::TokenId::new(0), atlas_core::TokenPosition::new(0)) }),
        Err(RuntimeError::HostStoreResidencyMismatch {
            group: failed,
            host: TierState::Resident,
            store_present: false,
        }) if failed == group
    ));

    let group = WeightGroupId::new(73);
    let (_directory, mut runtime) = runtime_fixture(group);
    require_ok(
        runtime.execute_scheduler_action(SchedulerAction::EnsureHost {
            group,
            operation_index: 0,
            execution: atlas_core::ExecutionContext::new(
                atlas_core::ExecutionTraceId::new(1),
                atlas_core::TokenId::new(0),
                atlas_core::TokenPosition::new(0),
            ),
        }),
    );
    require_ok(
        runtime
            .weights
            .residency
            .apply(group, ResidencyTransition::BeginHostEviction),
    );
    require_ok(
        runtime
            .weights
            .residency
            .apply(group, ResidencyTransition::CompleteHostEviction),
    );
    assert!(matches!(
        runtime.execute_scheduler_action(SchedulerAction::EnsureDevice { group, operation_index: 0, execution: atlas_core::ExecutionContext::new(atlas_core::ExecutionTraceId::new(1), atlas_core::TokenId::new(0), atlas_core::TokenPosition::new(0)) }),
        Err(RuntimeError::HostStoreResidencyMismatch {
            group: failed,
            host: TierState::Absent,
            store_present: true,
        }) if failed == group
    ));
}

#[test]
fn commit_failure_returns_staged_ownership_for_cleanup() {
    let group = WeightGroupId::new(75);
    let (_directory, mut runtime) = runtime_fixture(group);
    require_ok(
        runtime.execute_scheduler_action(SchedulerAction::EnsureHost {
            group,
            operation_index: 0,
            execution: atlas_core::ExecutionContext::new(
                atlas_core::ExecutionTraceId::new(1),
                atlas_core::TokenId::new(0),
                atlas_core::TokenPosition::new(0),
            ),
        }),
    );
    let probe = runtime.device_memory.probe();
    require_ok(runtime.weights.device_store.reserve_group(group, 1));
    require_ok(
        runtime
            .weights
            .residency
            .apply(group, ResidencyTransition::BeginDeviceTransfer),
    );
    let mut staged = StagedDeviceWeightGroup::new(group);
    let allocation = require_ok(runtime.device_memory.allocate_device_bytes(1));
    staged.push_allocation(allocation, 1);
    let primary = RuntimeError::DeviceStore {
        group,
        source: DeviceStoreError::GroupHasNoAllocations { group },
    };

    let error = fail_device_staging(
        &mut runtime.weights.device_store,
        &mut runtime.device_memory,
        &mut runtime.weights.residency,
        group,
        staged,
        primary,
    );

    assert!(matches!(
        error,
        RuntimeError::DeviceStore {
            source: DeviceStoreError::GroupHasNoAllocations { .. },
            ..
        }
    ));
    assert!(runtime.weights.device_store.group(group).is_none());
    assert_eq!(runtime.weights.device_store.reserved_bytes(), 0);
    assert_eq!(runtime.weights.device_store.reservation_group(), None);
    assert!(matches!(
        runtime.residency_state(group).map(ResidencyState::device),
        Some(TierState::Failed(_))
    ));
    assert_eq!(explicit_release_kinds(&probe), vec![ReleaseKind::Explicit]);
    assert!(runtime.host_store().group(group).is_some());
}

#[test]
fn completion_transition_failure_removes_committed_group_and_releases_allocations() {
    let group = WeightGroupId::new(76);
    let (_directory, mut runtime) = runtime_fixture(group);
    require_ok(
        runtime.execute_scheduler_action(SchedulerAction::EnsureHost {
            group,
            operation_index: 0,
            execution: atlas_core::ExecutionContext::new(
                atlas_core::ExecutionTraceId::new(1),
                atlas_core::TokenId::new(0),
                atlas_core::TokenPosition::new(0),
            ),
        }),
    );
    require_ok(
        runtime.execute_scheduler_action(SchedulerAction::EnsureDevice {
            group,
            operation_index: 0,
            execution: atlas_core::ExecutionContext::new(
                atlas_core::ExecutionTraceId::new(1),
                atlas_core::TokenId::new(0),
                atlas_core::TokenPosition::new(0),
            ),
        }),
    );
    let probe = runtime.device_memory.probe();
    assert_eq!(runtime.weights.device_store.resident_bytes(), 1);
    let primary = RuntimeError::Residency(crate::ResidencyError::UnknownGroup { group });

    let error = fail_committed_device_group(
        &mut runtime.weights.device_store,
        &mut runtime.device_memory,
        &mut runtime.weights.residency,
        group,
        primary,
    );

    match error {
        RuntimeError::DeviceCleanup {
            group: failed,
            detail,
        } => {
            assert_eq!(failed, group);
            assert!(matches!(detail.primary(), RuntimeError::Residency(_)));
            assert!(detail.residency().is_some());
            assert!(detail.release().is_none());
            assert!(detail.store().is_none());
            assert_eq!(detail.additional_release_failures(), 0);
        }
        other => panic!("expected a composite cleanup failure, got {other:?}"),
    }
    assert!(runtime.weights.device_store.group(group).is_none());
    assert_eq!(runtime.weights.device_store.resident_bytes(), 0);
    assert_eq!(explicit_release_kinds(&probe), vec![ReleaseKind::Explicit]);
}

#[test]
fn completion_transition_release_failure_quarantines_committed_capacity() {
    let group = WeightGroupId::new(79);
    let (_directory, mut runtime) =
        faulted_runtime_fixture(group, ReferenceFaultPlan::new().fail_release_on_call(1));
    require_ok(
        runtime.execute_scheduler_action(SchedulerAction::EnsureHost {
            group,
            operation_index: 0,
            execution: atlas_core::ExecutionContext::new(
                atlas_core::ExecutionTraceId::new(1),
                atlas_core::TokenId::new(0),
                atlas_core::TokenPosition::new(0),
            ),
        }),
    );
    require_ok(
        runtime.execute_scheduler_action(SchedulerAction::EnsureDevice {
            group,
            operation_index: 0,
            execution: atlas_core::ExecutionContext::new(
                atlas_core::ExecutionTraceId::new(1),
                atlas_core::TokenId::new(0),
                atlas_core::TokenPosition::new(0),
            ),
        }),
    );
    let probe = runtime.device_memory.probe();
    assert_eq!(runtime.weights.device_store.resident_bytes(), 1);
    assert_eq!(runtime.weights.device_store.quarantined_bytes(), 0);
    let primary = RuntimeError::Residency(crate::ResidencyError::UnknownGroup { group });

    let error = fail_committed_device_group(
        &mut runtime.weights.device_store,
        &mut runtime.device_memory,
        &mut runtime.weights.residency,
        group,
        primary,
    );

    match error {
        RuntimeError::DeviceCleanup { detail, .. } => {
            assert!(matches!(detail.primary(), RuntimeError::Residency(_)));
            assert!(matches!(
                detail.release(),
                Some(atlas_backend::BackendError::ReferenceMemoryFault {
                    operation: DeviceMemoryOperation::Release,
                    call: 1,
                })
            ));
        }
        other => panic!("expected a composite cleanup failure, got {other:?}"),
    }
    assert!(runtime.weights.device_store.group(group).is_none());
    assert_eq!(runtime.weights.device_store.resident_bytes(), 0);
    assert_eq!(runtime.weights.device_store.quarantined_bytes(), 1);
    assert_eq!(runtime.weights.device_store.available_bytes(), 0);
    assert_eq!(
        explicit_release_kinds(&probe),
        vec![ReleaseKind::DropFallback]
    );
    assert!(runtime.host_store().group(group).is_some());
}

#[test]
fn device_recovery_rejects_active_reservation() {
    let group = WeightGroupId::new(77);
    let (_directory, mut runtime) = runtime_fixture(group);
    require_ok(
        runtime.execute_scheduler_action(SchedulerAction::EnsureHost {
            group,
            operation_index: 0,
            execution: atlas_core::ExecutionContext::new(
                atlas_core::ExecutionTraceId::new(1),
                atlas_core::TokenId::new(0),
                atlas_core::TokenPosition::new(0),
            ),
        }),
    );
    require_ok(
        runtime
            .weights
            .residency
            .apply(group, ResidencyTransition::BeginDeviceTransfer),
    );
    require_ok(runtime.weights.residency.apply(
        group,
        ResidencyTransition::FailDevice(FailureKind::Transfer),
    ));
    require_ok(runtime.weights.device_store.reserve_group(group, 1));

    assert!(matches!(
        runtime.recover_device_group(group),
        Err(RuntimeError::DeviceRecoveryStoreMismatch {
            group: failed,
            store_present: false,
            reservation_group: Some(reserved),
        }) if failed == group && reserved == group
    ));
}

#[test]
fn device_recovery_rejects_committed_buffers() {
    let group = WeightGroupId::new(78);
    let (_directory, mut runtime) = runtime_fixture(group);
    require_ok(
        runtime.execute_scheduler_action(SchedulerAction::EnsureHost {
            group,
            operation_index: 0,
            execution: atlas_core::ExecutionContext::new(
                atlas_core::ExecutionTraceId::new(1),
                atlas_core::TokenId::new(0),
                atlas_core::TokenPosition::new(0),
            ),
        }),
    );
    require_ok(
        runtime.execute_scheduler_action(SchedulerAction::EnsureDevice {
            group,
            operation_index: 0,
            execution: atlas_core::ExecutionContext::new(
                atlas_core::ExecutionTraceId::new(1),
                atlas_core::TokenId::new(0),
                atlas_core::TokenPosition::new(0),
            ),
        }),
    );
    require_ok(
        runtime
            .weights
            .residency
            .apply(group, ResidencyTransition::BeginDeviceEviction),
    );
    require_ok(runtime.weights.residency.apply(
        group,
        ResidencyTransition::FailDevice(FailureKind::Eviction),
    ));

    assert!(matches!(
        runtime.recover_device_group(group),
        Err(RuntimeError::DeviceRecoveryStoreMismatch {
            group: failed,
            store_present: true,
            reservation_group: None,
        }) if failed == group
    ));
}

#[test]
fn host_eviction_is_rejected_during_device_loading() {
    let group = WeightGroupId::new(74);
    let (_directory, mut runtime) = runtime_fixture(group);
    require_ok(
        runtime.execute_scheduler_action(SchedulerAction::EnsureHost {
            group,
            operation_index: 0,
            execution: atlas_core::ExecutionContext::new(
                atlas_core::ExecutionTraceId::new(1),
                atlas_core::TokenId::new(0),
                atlas_core::TokenPosition::new(0),
            ),
        }),
    );
    require_ok(
        runtime
            .weights
            .residency
            .apply(group, ResidencyTransition::BeginDeviceTransfer),
    );

    assert!(matches!(
        runtime.evict_host_group(group),
        Err(RuntimeError::Residency(
            crate::ResidencyError::IllegalTransition { .. }
        ))
    ));
    assert!(runtime.host_store().group(group).is_some());
    assert_eq!(
        runtime.residency_state(group).map(ResidencyState::host),
        Some(TierState::Resident)
    );
}

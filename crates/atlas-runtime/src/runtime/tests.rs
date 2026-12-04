use std::fs;

use atlas_backend::DeviceMemoryOperation;
use atlas_backend_cpu::{
    ReferenceDeviceMemory, ReferenceFaultPlan, ReferenceOperation, ReleaseKind,
};
use atlas_checkpoint::CheckpointSource;
use atlas_core::{TensorSpec, WeightGroup, WeightGroupKind, WeightGroupMember};

use super::*;
use crate::{ResidencyTier, TierFailure};

use atlas_testkit::ok as require_ok;

pub(crate) fn count_waits(timeline: &[atlas_backend_cpu::ReferenceEvent]) -> u64 {
    let wait = ReferenceOperation::Memory(DeviceMemoryOperation::Synchronize);
    timeline.iter().filter(|e| e.operation() == wait).count() as u64
}

pub(crate) fn wait_after_launch(
    timeline: &[atlas_backend_cpu::ReferenceEvent],
    primitive: atlas_backend::NumericalPrimitive,
    call: u64,
) -> u64 {
    let launch = ReferenceOperation::Numerical {
        primitive,
        operation: atlas_backend::NumericalExecutionOperation::Execute,
    };
    let wait = ReferenceOperation::Memory(DeviceMemoryOperation::Synchronize);
    let mut launches = 0_u64;
    let mut waits = 0_u64;
    let mut target = None;
    for event in timeline {
        let operation = event.operation();
        if operation == wait {
            waits += 1;
            if target.is_some() {
                return waits;
            }
        } else if operation == launch {
            launches += 1;
            if launches == call && target.is_none() {
                target = Some(());
            }
        }
    }
    panic!("no wait follows launch {call} of {primitive:?}");
}

fn runtime_device_capacity(weights: u64) -> RuntimeDeviceCapacity {
    require_ok(RuntimeDeviceCapacity::new(
        DeviceStoreCapacity::new(weights),
        ActivationStoreCapacity::new(0),
    ))
}

fn embedding_runtime_fixture(
    faults: ReferenceFaultPlan,
) -> (
    tempfile::TempDir,
    Runtime<ReferenceDeviceMemory>,
    WeightGroupId,
) {
    let directory = require_ok(tempfile::tempdir());
    let path = directory.path().join("embedding.safetensors");
    let header = br#"{"embedding.weight":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]}}"#;
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header);
    for value in [1.0_f32, 2.0, 3.0, 4.0] {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    require_ok(fs::write(&path, bytes));
    let checkpoint = require_ok(CheckpointIndex::open(CheckpointSource::SingleFile(path)));
    let tensor = TensorId::from_name("embedding.weight");
    let group = WeightGroupId::new(80);
    let plan = require_ok(ModelPlan::new(
        "commit-failure",
        vec![TensorSpec::new(
            tensor,
            "embedding.weight",
            vec![2, 2],
            StoredDType::F32,
            None,
        )],
        vec![WeightGroup::new(
            group,
            WeightGroupKind::Embedding,
            vec![WeightGroupMember::new(tensor, TensorRole::Weight)],
        )],
        vec![atlas_core::Operation::new(
            OperationKind::Embedding,
            vec![group],
        )],
    ));
    let capacity = require_ok(RuntimeDeviceCapacity::new(
        DeviceStoreCapacity::new(16),
        ActivationStoreCapacity::new(8),
    ));
    let runtime = require_ok(Runtime::new(
        plan,
        checkpoint,
        HostStoreCapacity::new(16),
        capacity,
        ReferenceDeviceMemory::with_reported_capacity_and_fault_plan(24, faults),
    ));
    (directory, runtime, group)
}

fn stage_embedding_fixture(runtime: &mut Runtime<ReferenceDeviceMemory>, group: WeightGroupId) {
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
}

#[test]
fn embedding_cleanup_forced_commit_failure_recovers_and_releases_staged_output() {
    for (faults, quarantined) in [
        (ReferenceFaultPlan::new(), 0),
        (ReferenceFaultPlan::new().fail_release_on_call(1), 8),
    ] {
        let (_directory, mut runtime, group) = embedding_runtime_fixture(faults);
        stage_embedding_fixture(&mut runtime, group);
        runtime.activation_store.fail_next_commit_for_test();
        let probe = runtime.device_memory.probe();

        let result = runtime.execute_embedding_scheduler_action(SchedulerAction::Execute {
            operation_index: 0,
            input: OperationInput::Token {
                execution: atlas_core::ExecutionContext::new(
                    atlas_core::ExecutionTraceId::new(1),
                    atlas_core::TokenId::new(1),
                    atlas_core::TokenPosition::new(0),
                ),
            },
        });

        match result {
            Err(RuntimeError::ActivationStore {
                source: ActivationStoreError::AccountingOverflow,
                ..
            }) if quarantined == 0 => {}
            Err(RuntimeError::ActivationCleanup {
                primary,
                release: Some(_),
                ..
            }) if quarantined != 0
                && matches!(
                    *primary,
                    RuntimeError::ActivationStore {
                        source: ActivationStoreError::AccountingOverflow,
                        ..
                    }
                ) => {}
            other => panic!("unexpected forced commit result: {other:?}"),
        }
        assert!(
            runtime
                .activation_store
                .activation(ActivationId::new(1))
                .is_none()
        );
        assert_eq!(runtime.activation_store.resident_bytes(), 0);
        assert_eq!(runtime.activation_store.reserved_bytes(), 0);
        assert_eq!(runtime.activation_store.quarantined_bytes(), quarantined);
        assert_eq!(runtime.activation_store.available_bytes(), 8 - quarantined);
        assert!(runtime.weights.host_store.group(group).is_some());
        assert!(runtime.weights.device_store.group(group).is_some());
        let timeline = require_ok(probe.timeline());
        let operations: Vec<ReferenceOperation> = timeline
            .iter()
            .map(atlas_backend_cpu::ReferenceEvent::operation)
            .collect();
        assert!(operations.windows(3).any(|window| {
            window
                == [
                    ReferenceOperation::ExecuteEmbedding,
                    ReferenceOperation::Memory(DeviceMemoryOperation::Synchronize),
                    ReferenceOperation::Memory(DeviceMemoryOperation::Release),
                ]
        }));
        assert_eq!(
            timeline
                .iter()
                .filter(|event| event.release_kind() == Some(ReleaseKind::DropFallback))
                .count(),
            usize::from(quarantined != 0)
        );
    }
}

#[test]
fn activation_quarantine_eviction_composite_preserves_release_and_accounting_errors() {
    let faults = ReferenceFaultPlan::new().fail_release_on_call(1);
    let (_directory, mut runtime, group) = embedding_runtime_fixture(faults);
    stage_embedding_fixture(&mut runtime, group);
    let activation = match require_ok(runtime.execute_embedding_scheduler_action(
        SchedulerAction::Execute {
            operation_index: 0,
            input: OperationInput::Token {
                execution: atlas_core::ExecutionContext::new(
                    atlas_core::ExecutionTraceId::new(1),
                    atlas_core::TokenId::new(0),
                    atlas_core::TokenPosition::new(0),
                ),
            },
        },
    )) {
        SchedulerActionOutcome::Executed { activation, .. } => activation,
        other => panic!("unexpected outcome: {other:?}"),
    };
    runtime
        .activation_store
        .force_quarantined_bytes_for_test(u64::MAX);

    let result = runtime.evict_activation(activation);

    assert!(matches!(
        result,
        Err(RuntimeError::ActivationCleanup {
            primary,
            release: None,
            store: Some(store),
            additional_store_failures: 0,
            ..
        }) if matches!(*primary, RuntimeError::ActivationRelease { .. })
            && matches!(*store, ActivationStoreError::QuarantineOverflow)
    ));
    assert!(runtime.activation_store.activation(activation).is_none());
    assert!(runtime.weights.device_store.group(group).is_some());
}

#[test]
fn embedding_cleanup_multiple_allocations_continues_and_preserves_store_failures() {
    let device = atlas_backend::DeviceId::new(atlas_backend_cpu::CPU_BACKEND, 0);
    let mut store = DeviceActivationStore::new(ActivationStoreCapacity::new(8), device);
    let activation = require_ok(store.reserve(8));
    let mut backend = ReferenceDeviceMemory::with_reported_capacity_and_fault_plan(
        8,
        ReferenceFaultPlan::new().fail_release_on_call(1),
    );
    let probe = backend.probe();
    let first = require_ok(backend.allocate_device_bytes(4));
    let second = require_ok(backend.allocate_device_bytes(4));
    let mut staged = StagedDeviceActivation::new(
        activation,
        StoredDType::F32,
        vec![1, 2],
        8,
        device,
        DeviceActivationSpan::new(0, 0, 4),
    );
    staged.push_allocation(first, 4);
    staged.push_allocation(second, 4);
    let primary = RuntimeError::ActivationStore {
        activation,
        source: ActivationStoreError::SpanLengthMismatch {
            expected: 8,
            actual: 4,
        },
    };

    let result = cleanup_staged_activation(
        &mut store,
        &mut backend,
        activation,
        staged,
        primary,
        atlas_core::ExecutionContext::new(
            atlas_core::ExecutionTraceId::new(1),
            atlas_core::TokenId::new(0),
            atlas_core::TokenPosition::new(0),
        ),
        0,
    );

    assert!(matches!(
        result,
        RuntimeError::ActivationCleanup {
            release: Some(_),
            additional_release_failures: 0,
            store: None,
            additional_store_failures: 0,
            ..
        }
    ));
    assert_eq!(store.reserved_bytes(), 0);
    assert_eq!(store.quarantined_bytes(), 4);
    assert_eq!(store.available_bytes(), 4);
    let timeline = require_ok(probe.timeline());
    let releases: Vec<(u64, ReleaseKind)> = timeline
        .iter()
        .filter_map(|event| {
            let kind = event.release_kind()?;
            let serial = event.allocation()?;
            Some((serial.value(), kind))
        })
        .collect();
    assert_eq!(
        releases,
        vec![(2, ReleaseKind::Explicit), (1, ReleaseKind::DropFallback)]
    );
    assert_eq!(
        timeline
            .iter()
            .filter(|event| {
                event.operation() == ReferenceOperation::Memory(DeviceMemoryOperation::Release)
                    && event.allocation().map(|serial| serial.value()) == Some(1)
            })
            .count(),
        2
    );

    let activation = require_ok(store.reserve(4));
    let mut second_backend = ReferenceDeviceMemory::with_reported_capacity_and_fault_plan(
        4,
        ReferenceFaultPlan::new().fail_release_on_call(1),
    );
    let allocation = require_ok(second_backend.allocate_device_bytes(4));
    let mut staged = StagedDeviceActivation::new(
        activation,
        StoredDType::F32,
        vec![1, 1],
        4,
        device,
        DeviceActivationSpan::new(0, 0, 4),
    );
    staged.push_allocation(allocation, 4);
    store.force_quarantined_bytes_for_test(u64::MAX);
    store.force_reservation_id_for_test(ActivationId::new(999));
    let result = cleanup_staged_activation(
        &mut store,
        &mut second_backend,
        activation,
        staged,
        RuntimeError::ActivationByteOverflow {
            tensor: TensorId::new(999),
        },
        atlas_core::ExecutionContext::new(
            atlas_core::ExecutionTraceId::new(1),
            atlas_core::TokenId::new(0),
            atlas_core::TokenPosition::new(0),
        ),
        0,
    );
    assert!(matches!(
        result,
        RuntimeError::ActivationCleanup {
            store: Some(store),
            additional_store_failures: 1,
            ..
        } if matches!(*store, ActivationStoreError::QuarantineOverflow)
    ));
}

#[test]
fn embedding_execution_detects_residency_store_disagreement_both_directions() {
    let (_directory, mut runtime, group) = embedding_runtime_fixture(ReferenceFaultPlan::new());
    stage_embedding_fixture(&mut runtime, group);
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
        runtime.execute_embedding_scheduler_action(SchedulerAction::Execute {
            operation_index: 0,
            input: OperationInput::Token {
                execution: atlas_core::ExecutionContext::new(
                    atlas_core::ExecutionTraceId::new(1),
                    atlas_core::TokenId::new(0),
                    atlas_core::TokenPosition::new(0)
                )
            },
        }),
        Err(RuntimeError::DeviceStoreResidencyMismatch {
            device: TierState::Absent,
            store_present: true,
            ..
        })
    ));

    let (_directory, mut runtime, group) = embedding_runtime_fixture(ReferenceFaultPlan::new());
    stage_embedding_fixture(&mut runtime, group);
    let removed = require_ok(runtime.weights.device_store.remove_group_unchecked(group));
    assert!(matches!(
        runtime.execute_embedding_scheduler_action(SchedulerAction::Execute {
            operation_index: 0,
            input: OperationInput::Token {
                execution: atlas_core::ExecutionContext::new(
                    atlas_core::ExecutionTraceId::new(1),
                    atlas_core::TokenId::new(0),
                    atlas_core::TokenPosition::new(0)
                )
            },
        }),
        Err(RuntimeError::DeviceStoreResidencyMismatch {
            device: TierState::Resident,
            store_present: false,
            ..
        })
    ));
    drop(removed);
}

#[test]
fn embedding_execution_detects_complete_store_metadata_disagreement() {
    let (_directory, mut runtime, group) = embedding_runtime_fixture(ReferenceFaultPlan::new());
    stage_embedding_fixture(&mut runtime, group);
    let expected = match runtime.weights.expected_groups.get_mut(&group) {
        Some(value) => value,
        None => panic!("embedding expected group is absent"),
    };
    expected.tensors[0].shape = vec![4, 1];
    expected.tensors[0].byte_len = 16;

    assert!(matches!(
        runtime.execute_embedding_scheduler_action(SchedulerAction::Execute {
            operation_index: 0,
            input: OperationInput::Token {
                execution: atlas_core::ExecutionContext::new(
                    atlas_core::ExecutionTraceId::new(1),
                    atlas_core::TokenId::new(0),
                    atlas_core::TokenPosition::new(0)
                )
            },
        }),
        Err(RuntimeError::DeviceStoreContentsMismatch { .. })
    ));
    assert!(runtime.weights.host_store.group(group).is_some());
    assert!(runtime.weights.device_store.group(group).is_some());
}

#[test]
fn stored_byte_geometry_uses_ceil_for_sub_byte_dtypes_and_checks_overflow() {
    let tensor = TensorId::new(1);
    assert_eq!(
        require_ok(stored_byte_len(tensor, &[3], StoredDType::F4)),
        2
    );
    assert!(matches!(
        stored_byte_len(tensor, &[u64::MAX, 2], StoredDType::U8),
        Err(RuntimeError::StoredByteLengthOverflow { tensor: failed }) if failed == tensor
    ));
}

#[test]
fn runtime_host_eviction_preserves_an_independent_resident_device_tier() {
    let directory = require_ok(tempfile::tempdir());
    let path = directory.path().join("one.safetensors");
    let header = br#"{"weight":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#;
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header);
    bytes.push(7);
    require_ok(fs::write(&path, bytes));
    let checkpoint = require_ok(CheckpointIndex::open(CheckpointSource::SingleFile(path)));
    let tensor = TensorId::from_name("weight");
    let group = WeightGroupId::new(9);
    let plan = require_ok(ModelPlan::new(
        "eviction-device-preservation",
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
    let mut runtime = require_ok(Runtime::new(
        plan,
        checkpoint,
        HostStoreCapacity::new(1),
        runtime_device_capacity(0),
        ReferenceDeviceMemory::new(),
    ));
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

    require_ok(runtime.evict_host_group(group));

    let state = match runtime.residency_state(group) {
        Some(value) => value,
        None => panic!("residency group missing"),
    };
    assert_eq!(state.host(), TierState::Absent);
    assert_eq!(state.device(), TierState::Resident);
    assert_ne!(
        state.device(),
        TierState::Failed(TierFailure::new(
            ResidencyTier::Device,
            FailureKind::Eviction,
        ))
    );
}

#[test]
fn resident_state_without_complete_buffers_is_a_typed_invariant_failure() {
    let directory = require_ok(tempfile::tempdir());
    let path = directory.path().join("one.safetensors");
    let header = br#"{"weight":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#;
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header);
    bytes.push(7);
    require_ok(fs::write(&path, bytes));
    let checkpoint = require_ok(CheckpointIndex::open(CheckpointSource::SingleFile(path)));
    let tensor = TensorId::from_name("weight");
    let group = WeightGroupId::new(10);
    let plan = require_ok(ModelPlan::new(
        "resident-store-mismatch",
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
    let mut runtime = require_ok(Runtime::new(
        plan,
        checkpoint,
        HostStoreCapacity::new(1),
        runtime_device_capacity(0),
        ReferenceDeviceMemory::new(),
    ));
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
        runtime.execute_scheduler_action(SchedulerAction::EnsureHost { group, operation_index: 0, execution: atlas_core::ExecutionContext::new(atlas_core::ExecutionTraceId::new(1), atlas_core::TokenId::new(0), atlas_core::TokenPosition::new(0)) }),
        Err(RuntimeError::HostStoreResidencyMismatch {
            group: failed_group,
            host: TierState::Resident,
            store_present: false,
        }) if failed_group == group
    ));
}

#[test]
fn absent_state_with_owned_buffers_is_a_typed_invariant_failure() {
    let directory = require_ok(tempfile::tempdir());
    let path = directory.path().join("one.safetensors");
    let header = br#"{"weight":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#;
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header);
    bytes.push(7);
    require_ok(fs::write(&path, bytes));
    let checkpoint = require_ok(CheckpointIndex::open(CheckpointSource::SingleFile(path)));
    let tensor = TensorId::from_name("weight");
    let group = WeightGroupId::new(11);
    let plan = require_ok(ModelPlan::new(
        "absent-store-mismatch",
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
    let mut runtime = require_ok(Runtime::new(
        plan,
        checkpoint,
        HostStoreCapacity::new(1),
        runtime_device_capacity(0),
        ReferenceDeviceMemory::new(),
    ));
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
        runtime.execute_scheduler_action(SchedulerAction::EnsureHost { group, operation_index: 0, execution: atlas_core::ExecutionContext::new(atlas_core::ExecutionTraceId::new(1), atlas_core::TokenId::new(0), atlas_core::TokenPosition::new(0)) }),
        Err(RuntimeError::HostStoreResidencyMismatch {
            group: failed_group,
            host: TierState::Absent,
            store_present: true,
        }) if failed_group == group
    ));
}

#[test]
fn eviction_with_missing_buffers_fails_the_active_eviction() {
    let directory = require_ok(tempfile::tempdir());
    let path = directory.path().join("one.safetensors");
    let header = br#"{"weight":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#;
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header);
    bytes.push(7);
    require_ok(fs::write(&path, bytes));
    let checkpoint = require_ok(CheckpointIndex::open(CheckpointSource::SingleFile(path)));
    let tensor = TensorId::from_name("weight");
    let group = WeightGroupId::new(12);
    let plan = require_ok(ModelPlan::new(
        "eviction-missing-buffer",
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
    let mut runtime = require_ok(Runtime::new(
        plan,
        checkpoint,
        HostStoreCapacity::new(1),
        runtime_device_capacity(0),
        ReferenceDeviceMemory::new(),
    ));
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
        runtime.evict_host_group(group),
        Err(RuntimeError::HostStore {
            source: crate::HostStoreError::MissingGroup { group: failed_group },
            ..
        }) if failed_group == group
    ));
    assert!(matches!(
        runtime.residency_state(group).map(ResidencyState::host),
        Some(TierState::Failed(failure))
            if failure == TierFailure::new(ResidencyTier::Host, FailureKind::Eviction)
    ));
}

#[test]
fn a_failed_host_copy_release_does_not_fail_the_device_load() {
    let (_directory, runtime, group) = embedding_runtime_fixture(ReferenceFaultPlan::new());
    let mut runtime = runtime;
    stage_embedding_fixture(&mut runtime, group);
    let mut runtime = runtime.with_weight_eviction(WeightEvictionPolicy::LeastRecentlyUsed);
    require_ok(runtime.weights.host_store.rollback_group(group));
    let execution = atlas_core::ExecutionContext::new(
        atlas_core::ExecutionTraceId::new(1),
        atlas_core::TokenId::new(0),
        atlas_core::TokenPosition::new(0),
    );
    let device = SchedulerAction::EnsureDevice {
        group,
        operation_index: 0,
        execution,
    };
    assert!(matches!(
        runtime.execute_scheduler_action(device.clone()),
        Ok(SchedulerActionOutcome::DeviceCacheHit { group: hit, .. }) if hit == group
    ));
    let state = require_ok(runtime.residency_state(group).ok_or("group"));
    assert_eq!(state.device(), TierState::Resident);
    assert_eq!(
        state.host(),
        TierState::Failed(TierFailure::new(ResidencyTier::Host, FailureKind::Eviction))
    );
    assert!(runtime.execute_scheduler_action(device).is_ok());
    assert!(matches!(
        runtime.execute_scheduler_action(SchedulerAction::EnsureHost {
            group,
            operation_index: 0,
            execution,
        }),
        Err(RuntimeError::HostStateNotReady { .. })
    ));
    require_ok(runtime.recover_host_group(group));
}

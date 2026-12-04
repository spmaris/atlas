use super::*;
use atlas_backend::DeviceMemoryOperation;
use atlas_backend_cpu::{
    ReferenceDeviceMemory, ReferenceFaultPlan, ReferenceOperation, ReleaseKind,
};
use atlas_core::{
    ExecutionContext, ExecutionTraceId, Operation, TensorSpec, TokenId, TokenPosition, WeightGroup,
    WeightGroupMember,
};

use atlas_testkit::ok;
fn execution() -> ExecutionContext {
    ExecutionContext::new(
        ExecutionTraceId::new(91),
        TokenId::new(2),
        TokenPosition::new(5),
    )
}

#[test]
fn memory_only_entry_point_identifies_the_required_linear_boundary() {
    let (_dir, mut r, input) = fixture(ReferenceFaultPlan::new(), 3);
    assert!(matches!(
        r.execute_scheduler_action(SchedulerAction::Execute {
            operation_index: 0,
            input: OperationInput::Activation {
                execution: execution(),
                activation: input
            }
        }),
        Err(RuntimeError::LinearExecutionBackendRequired { operation: 0 })
    ));
}
fn fixture(
    faults: ReferenceFaultPlan,
    columns: u64,
) -> (
    tempfile::TempDir,
    Runtime<ReferenceDeviceMemory>,
    ActivationId,
) {
    let dir = ok(tempfile::tempdir());
    let path = dir.path().join("head.safetensors");
    let header = br#"{"head":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]}}"#;
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header);
    bytes.extend([0; 24]);
    ok(std::fs::write(&path, bytes));
    let plan = ok(ModelPlan::new(
        "head",
        vec![TensorSpec::new(
            TensorId::new(2),
            "head",
            vec![2, 3],
            StoredDType::F32,
            None,
        )],
        vec![WeightGroup::new(
            WeightGroupId::new(2),
            WeightGroupKind::LanguageModelHead,
            vec![WeightGroupMember::new(TensorId::new(2), TensorRole::Weight)],
        )],
        vec![Operation::new(
            OperationKind::LanguageModelHead,
            vec![WeightGroupId::new(2)],
        )],
    ));
    let mut r = ok(Runtime::new(
        plan,
        ok(CheckpointIndex::open(
            atlas_checkpoint::CheckpointSource::SingleFile(path),
        )),
        HostStoreCapacity::new(24),
        ok(RuntimeDeviceCapacity::new(
            DeviceStoreCapacity::new(24),
            ActivationStoreCapacity::new(32),
        )),
        ReferenceDeviceMemory::with_reported_capacity_and_fault_plan(56, faults),
    ));
    let input = ok(r.activation_store.reserve(columns * 4));
    let a = ok(r.device_memory.allocate_device_bytes(columns * 4));
    let mut staged = StagedDeviceActivation::new(
        input,
        StoredDType::F32,
        vec![1, columns],
        columns * 4,
        r.device_memory.device().id(),
        DeviceActivationSpan::new(0, 0, columns * 4),
    );
    staged.push_allocation(a, columns * 4);
    ok(r.activation_store.commit(input, staged));
    for action in ok(r.next_actions(
        0,
        Some(OperationInput::Activation {
            execution: execution(),
            activation: input,
        }),
        None,
    )) {
        if !matches!(action, SchedulerAction::Execute { .. }) {
            ok(r.execute_scheduler_action(action));
        }
    }
    (dir, r, input)
}
fn execute(
    r: &mut Runtime<ReferenceDeviceMemory>,
    input: ActivationId,
) -> Result<SchedulerActionOutcome, RuntimeError> {
    r.execute_linear_scheduler_action(SchedulerAction::Execute {
        operation_index: 0,
        input: OperationInput::Activation {
            execution: execution(),
            activation: input,
        },
    })
}

#[test]
fn failed_linear_commit_preserves_input_and_primary_error_with_optional_quarantine() {
    for fail_release in [false, true] {
        let faults = if fail_release {
            ReferenceFaultPlan::new().fail_release_on_call(1)
        } else {
            ReferenceFaultPlan::new()
        };
        let (_dir, mut r, input) = fixture(faults, 3);
        let probe = r.device_memory.probe();
        r.activation_store.fail_next_commit_for_test();
        let result = execute(&mut r, input);
        if fail_release {
            assert!(
                matches!(result,Err(RuntimeError::ActivationCleanup{primary,release:Some(_),..}) if matches!(*primary,RuntimeError::ActivationStore{source:ActivationStoreError::AccountingOverflow,..}))
            );
        } else {
            assert!(matches!(
                result,
                Err(RuntimeError::ActivationStore {
                    source: ActivationStoreError::AccountingOverflow,
                    ..
                })
            ));
        }
        assert!(r.activation_store.activation(input).is_some());
        assert!(
            r.activation_store
                .activation(ActivationId::new(2))
                .is_none()
        );
        assert_eq!(r.activation_store.resident_bytes(), 12);
        assert_eq!(r.activation_store.reserved_bytes(), 0);
        assert_eq!(
            r.activation_store.quarantined_bytes(),
            if fail_release { 8 } else { 0 }
        );
        assert!(
            r.weights
                .device_store
                .group(WeightGroupId::new(2))
                .is_some()
        );
        let timeline = ok(probe.timeline());
        assert_eq!(
            timeline
                .iter()
                .filter(|e| e.operation()
                    == ReferenceOperation::Memory(DeviceMemoryOperation::Release)
                    && e.release_kind() != Some(ReleaseKind::DropFallback))
                .count(),
            1
        );
        assert_eq!(
            timeline
                .iter()
                .filter(|e| e.release_kind() == Some(ReleaseKind::DropFallback))
                .count(),
            usize::from(fail_release)
        );
    }
}

#[test]
fn linear_metadata_rejections_precede_allocation_and_preserve_stores() {
    for case in 0..7 {
        let (_dir, mut r, input) = fixture(ReferenceFaultPlan::new(), 3);
        let expected = r
            .weights
            .expected_groups
            .get_mut(&WeightGroupId::new(2))
            .expect("head");
        match case {
            0 => expected.kind = WeightGroupKind::Embedding,
            1 => expected.tensors[0].role = TensorRole::Auxiliary,
            2 => expected.tensors[0].shape = vec![6],
            3 => expected.tensors[0].stored_dtype = StoredDType::U8,
            4 => expected.tensors[0].byte_len = 20,
            5 => expected.tensors[0].shape = vec![0, 3],
            6 => expected.tensors.clear(),
            _ => panic!("case"),
        }
        let probe = r.device_memory.probe();
        let before = ok(probe.timeline()).len();
        assert!(execute(&mut r, input).is_err());
        assert_eq!(ok(probe.timeline()).len(), before);
        assert!(r.activation_store.activation(input).is_some());
        assert_eq!(r.activation_store.reserved_bytes(), 0);
        assert!(
            r.weights
                .device_store
                .group(WeightGroupId::new(2))
                .is_some()
        );
    }
}

#[test]
fn input_feature_mismatch_and_nonresident_weights_do_not_allocate_output() {
    let (_dir, mut r, input) = fixture(ReferenceFaultPlan::new(), 2);
    let probe = r.device_memory.probe();
    let before = ok(probe.timeline()).len();
    assert!(matches!(
        execute(&mut r, input),
        Err(RuntimeError::LinearContract {
            contract: LinearContract::InputFeatures,
            ..
        })
    ));
    assert_eq!(ok(probe.timeline()).len(), before);
    ok(r.evict_device_group(WeightGroupId::new(2)));
    let before = ok(probe.timeline()).len();
    assert!(matches!(
        execute(&mut r, input),
        Err(RuntimeError::DeviceStateNotReady { .. })
    ));
    assert_eq!(ok(probe.timeline()).len(), before);
    assert!(r.activation_store.activation(input).is_some());
}

#[test]
fn linear_shutdown_releases_both_activations_before_weights_even_after_release_failure() {
    let (_dir, mut r, input) = fixture(ReferenceFaultPlan::new().fail_release_on_call(1), 3);
    let probe = r.device_memory.probe();
    ok(execute(&mut r, input));
    let before = ok(probe.timeline()).len();
    drop(r);
    let timeline = ok(probe.timeline());
    let releases: Vec<_> = timeline[before..]
        .iter()
        .filter(|e| {
            e.operation() == ReferenceOperation::Memory(DeviceMemoryOperation::Release)
                && e.release_kind() != Some(ReleaseKind::DropFallback)
        })
        .map(|e| e.byte_len())
        .collect();
    assert_eq!(releases, [12, 8, 24]);
}

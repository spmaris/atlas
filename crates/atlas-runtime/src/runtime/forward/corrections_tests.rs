use super::*;
use crate::{
    ActivationStoreCapacity, DeviceStoreCapacity, HostStoreCapacity, RuntimeDeviceCapacity,
};
use atlas_backend::DeviceMemoryOperation;
use atlas_backend_cpu::{
    ReferenceDeviceMemory, ReferenceFaultPlan, ReferenceOperation, ReleaseKind,
};
use atlas_core::{ExecutionTraceId, TokenPosition};
use atlas_models::{
    ModelAdapter,
    synthetic::{SyntheticMoeAdapter, SyntheticMoeConfig},
};

use atlas_testkit::forward_fixture as fixtures;

use atlas_testkit::ok;

fn context() -> ExecutionContext {
    ExecutionContext::new(
        ExecutionTraceId::new(9911),
        TokenId::new(3),
        TokenPosition::new(0),
    )
}

fn fixture(faults: ReferenceFaultPlan) -> (tempfile::TempDir, Runtime<ReferenceDeviceMemory>) {
    let config = SyntheticMoeConfig::tiny();
    let (directory, checkpoint, _) = fixtures::build_synthetic_checkpoint(&config);
    let plan = ok(SyntheticMoeAdapter.build_plan(&config, &checkpoint));
    let runtime = ok(Runtime::new(
        plan,
        checkpoint,
        HostStoreCapacity::new(65536),
        ok(RuntimeDeviceCapacity::new(
            DeviceStoreCapacity::new(65536),
            ActivationStoreCapacity::new(256),
        )),
        ReferenceDeviceMemory::with_reported_capacity_and_fault_plan(131072, faults),
    ));
    (directory, runtime)
}

fn prepare(
    runtime: &mut Runtime<ReferenceDeviceMemory>,
    operation: usize,
    input: OperationInput,
) -> SchedulerAction {
    let mut execute = None;
    for action in ok(runtime.next_actions(operation, Some(input), None)) {
        match action {
            SchedulerAction::Execute { .. } => execute = Some(action),
            _ => {
                ok(runtime.execute_scheduler_action(action));
            }
        }
    }
    execute.expect("one execute action")
}

fn waits(runtime: &Runtime<ReferenceDeviceMemory>) -> u64 {
    ok(runtime.device_memory().probe().timeline())
        .iter()
        .filter(|e| e.operation() == ReferenceOperation::Memory(DeviceMemoryOperation::Synchronize))
        .count() as u64
}

fn embedding(runtime: &mut Runtime<ReferenceDeviceMemory>) -> ActivationId {
    let action = prepare(
        runtime,
        0,
        OperationInput::Token {
            execution: context(),
        },
    );
    match ok(runtime.execute_embedding_scheduler_action(action)) {
        SchedulerActionOutcome::Executed { activation, .. } => activation,
        other => panic!("not executed: {other:?}"),
    }
}

fn read(runtime: &Runtime<ReferenceDeviceMemory>, id: ActivationId) -> Vec<u8> {
    let activation = runtime
        .activation_store
        .activation(id)
        .expect("valid input");
    let span = activation.span();
    ok(runtime.device_memory.read_allocation_bytes(
        activation.allocations()[span.allocation_index()].allocation(),
        span.offset(),
        span.length(),
    ))
}

fn weight_contents(runtime: &Runtime<ReferenceDeviceMemory>) -> Vec<(WeightGroupId, Vec<u8>)> {
    let mut contents = Vec::new();
    for group in runtime.plan.weight_groups() {
        if let Some(stored) = runtime.weights.device_store.group(group.id()) {
            for owned in stored.allocations() {
                contents.push((
                    group.id(),
                    ok(runtime.device_memory.read_allocation_bytes(
                        owned.allocation(),
                        0,
                        owned.byte_len(),
                    )),
                ));
            }
        }
    }
    contents
}

#[test]
fn every_forward_activation_commit_failure_is_injected_at_commit_and_leaves_no_output() {
    let (_directory, mut baseline) = fixture(ReferenceFaultPlan::new());
    let baseline_outcome = ok(baseline.execute_single_token_forward(context()));
    assert_eq!(baseline_outcome.logits().value(), 49);
    for successful_commits in 0..49 {
        let (_directory, mut runtime) = fixture(ReferenceFaultPlan::new());
        let probe = runtime.device_memory.probe();
        runtime
            .activation_store
            .fail_commit_after_for_test(successful_commits);
        let error = runtime
            .execute_single_token_forward(context())
            .expect_err("injected commit failure");
        assert!(
            matches!(error, RuntimeError::ActivationStore {
            activation,
            source: ActivationStoreError::AccountingOverflow,
        } if activation.value() == successful_commits + 1),
            "commit {successful_commits}: {error:?}"
        );
        assert_eq!(runtime.activation_store.resident_bytes(), 0);
        assert_eq!(runtime.activation_store.reserved_bytes(), 0);
        assert_eq!(runtime.activation_store.quarantined_bytes(), 0);
        let releases: Vec<_> = ok(probe.events())
            .into_iter()
            .filter(|event| event.operation() == DeviceMemoryOperation::Release)
            .collect();
        assert_eq!(releases.len() as u64, successful_commits + 1);
        assert!(
            releases
                .iter()
                .all(|event| event.release_kind() == Some(ReleaseKind::Explicit))
        );
        let allocations: std::collections::BTreeSet<_> = releases
            .iter()
            .map(|event| event.allocation().expect("released activation allocation"))
            .collect();
        assert_eq!(
            allocations.len(),
            releases.len(),
            "no activation released twice"
        );
    }
}

#[test]
fn residual_and_normalization_commit_failures_preserve_inputs_weights_and_cleanup_errors() {
    for normalization in [false, true] {
        for fail_cleanup in [false, true] {
            let faults = if fail_cleanup {
                ReferenceFaultPlan::new().fail_release_on_call(1)
            } else {
                ReferenceFaultPlan::new()
            };
            let (_directory, mut runtime) = fixture(faults);
            let left = embedding(&mut runtime);
            let right = embedding(&mut runtime);
            let before_left = read(&runtime, left);
            let before_right = read(&runtime, right);
            let operation = if normalization { 9 } else { 4 };
            let input = if normalization {
                OperationInput::Activation {
                    execution: context(),
                    activation: left,
                }
            } else {
                OperationInput::Residual {
                    execution: context(),
                    left,
                    right,
                }
            };
            let action = prepare(&mut runtime, operation, input);
            let weight_bytes = runtime.weights.device_store.resident_bytes();
            let weights = weight_contents(&runtime);
            runtime.activation_store.fail_next_commit_for_test();
            let error = if normalization {
                runtime.execute_final_normalization_scheduler_action(action)
            } else {
                runtime.execute_residual_scheduler_action(action)
            }
            .expect_err("commit must fail");
            if fail_cleanup {
                assert!(
                    matches!(error, RuntimeError::ActivationCleanup { primary, release: Some(_), .. }
                    if matches!(*primary, RuntimeError::ActivationStore { source: ActivationStoreError::AccountingOverflow, .. }))
                );
            } else {
                assert!(matches!(
                    error,
                    RuntimeError::ActivationStore {
                        source: ActivationStoreError::AccountingOverflow,
                        ..
                    }
                ));
            }
            assert_eq!(read(&runtime, left), before_left);
            assert_eq!(read(&runtime, right), before_right);
            assert_eq!(runtime.weights.device_store.resident_bytes(), weight_bytes);
            assert_eq!(weight_contents(&runtime), weights);
            assert_eq!(runtime.activation_store.resident_bytes(), 64);
            assert_eq!(runtime.activation_store.reserved_bytes(), 0);
            assert_eq!(
                runtime.activation_store.quarantined_bytes(),
                if fail_cleanup { 32 } else { 0 }
            );
            ok(runtime.evict_activation(left));
            ok(runtime.evict_activation(right));
            assert_eq!(
                runtime.activation_store.quarantined_bytes(),
                if fail_cleanup { 32 } else { 0 }
            );
        }
    }
}

#[test]
fn embedding_attention_and_linear_measure_sync_failures_separately_from_execution() {
    use crate::observability::ExecutionMeasurements;
    use atlas_backend::NumericalExecutionOperation;
    let stage = |faults: ReferenceFaultPlan, operation: usize| {
        let (directory, mut runtime) = fixture(faults);
        let input = if operation == 0 {
            OperationInput::Token {
                execution: context(),
            }
        } else {
            OperationInput::Activation {
                execution: context(),
                activation: embedding(&mut runtime),
            }
        };
        let action = prepare(&mut runtime, operation, input);
        (directory, runtime, action)
    };
    for operation in [0, 1, 10] {
        let (_clean_directory, clean, _) = stage(ReferenceFaultPlan::new(), operation);
        let faults = ReferenceFaultPlan::new().fail_wait_on_call(waits(&clean) + 1);
        let (_directory, mut runtime, action) = stage(faults, operation);
        let mut measurements = ExecutionMeasurements::default();
        let result = match operation {
            0 => runtime.execute_embedding_scheduler_action_measured(action, &mut measurements),
            1 => runtime.execute_attention_scheduler_action_measured(action, &mut measurements),
            _ => runtime.execute_linear_scheduler_action_measured(action, &mut measurements),
        };
        let error = result.expect_err("numerical synchronization must fail");
        assert!(match operation {
            0 => matches!(error, RuntimeError::EmbeddingSynchronize { .. }),
            1 => matches!(
                error,
                RuntimeError::AttentionBackend {
                    phase: NumericalExecutionOperation::Synchronize,
                    ..
                }
            ),
            _ => matches!(
                error,
                RuntimeError::LinearBackend {
                    phase: atlas_backend::LinearExecutionOperation::Synchronize,
                    ..
                }
            ),
        });
        assert!(
            measurements.execution_nanoseconds > 0,
            "operation {operation}"
        );
        assert!(
            measurements.synchronization_nanoseconds > 0,
            "operation {operation}"
        );
        assert_eq!(runtime.activation_store.reserved_bytes(), 0);
        assert_eq!(
            runtime.activation_store.resident_bytes(),
            if operation == 0 { 0 } else { 32 }
        );
    }
}

#[test]
fn forward_failure_summary_records_embedding_sync_without_counting_preparation() {
    let first_wait = {
        let (_clean_directory, mut clean) = fixture(ReferenceFaultPlan::new());
        let _action = prepare(
            &mut clean,
            0,
            OperationInput::Token {
                execution: context(),
            },
        );
        waits(&clean) + 1
    };
    let (_directory, mut runtime) =
        fixture(ReferenceFaultPlan::new().fail_wait_on_call(first_wait));
    let _action = prepare(
        &mut runtime,
        0,
        OperationInput::Token {
            execution: context(),
        },
    );
    let mut token = TokenExecution::new(context());
    let mut slots = [None; 4];
    let error = runtime
        .run_forward_plan(context(), &mut token, &mut slots, None, false)
        .expect_err("embedding sync");
    assert!(matches!(error, RuntimeError::EmbeddingSynchronize { .. }));
    assert_eq!(token.summary.preparation_nanoseconds, 0);
    assert!(token.summary.execution_nanoseconds > 0);
    assert!(token.summary.synchronization_nanoseconds > 0);
    assert!(slots.iter().all(Option::is_none));
}

#[test]
fn logits_readback_is_not_execution_and_only_synchronized_bytes_are_confirmed() {
    for failure in [0, 1, 2] {
        let faults = match failure {
            1 => ReferenceFaultPlan::new().fail_router_readback_on_call(1),
            2 => {
                let (_clean_directory, mut clean) = fixture(ReferenceFaultPlan::new());
                embedding(&mut clean);
                ReferenceFaultPlan::new().fail_wait_on_call(waits(&clean) + 1)
            }
            _ => ReferenceFaultPlan::new(),
        };
        let (_directory, mut runtime) = fixture(faults);
        let activation = embedding(&mut runtime);
        let mut token = TokenExecution::new(context());
        let result = runtime.read_and_select_logits(10, activation, 8, &mut token);
        assert_eq!(result.is_ok(), failure == 0);
        assert_eq!(token.summary.execution_nanoseconds, 0);
        assert!(token.summary.logits_readback_nanoseconds > 0);
        assert_eq!(token.summary.logits_readback_bytes_attempted, 32);
        assert_eq!(
            token.summary.logits_readback_bytes,
            if failure == 0 { 32 } else { 0 }
        );
        assert_eq!(
            token.summary.logits_readback_bytes_uncertain,
            if failure == 2 { 32 } else { 0 }
        );
        assert_eq!(read(&runtime, activation).len(), 32);
    }
}

struct RowsTestAllocation {
    device: DeviceId,
    bytes: u64,
}

impl DeviceAllocation for RowsTestAllocation {
    fn device_id(&self) -> DeviceId {
        self.device
    }

    fn byte_len(&self) -> u64 {
        self.bytes
    }

    fn is_released(&self) -> bool {
        false
    }
}

fn commit_rows(
    store: &mut DeviceActivationStore<RowsTestAllocation>,
    device: DeviceId,
    rows: u64,
    width: u64,
) -> ActivationId {
    let bytes = rows * width * 4;
    let id = ok(store.reserve(bytes));
    let mut staged = StagedDeviceActivation::new(
        id,
        StoredDType::F32,
        vec![rows, width],
        bytes,
        device,
        DeviceActivationSpan::new(0, 0, bytes),
    );
    staged.push_allocation(RowsTestAllocation { device, bytes }, bytes);
    match store.commit(id, staged) {
        Ok(()) => id,
        Err(failure) => panic!("commit failed: {:?}", failure.error()),
    }
}

#[test]
fn one_dimensional_view_accepts_one_row_and_rejects_every_other_row_count() {
    let device = DeviceId::new(atlas_backend_cpu::CPU_BACKEND, 0);
    let mut store = DeviceActivationStore::new(ActivationStoreCapacity::new(1024), device);
    let single = commit_rows(&mut store, device, 1, 4);
    let double = commit_rows(&mut store, device, 2, 4);
    let quad = commit_rows(&mut store, device, 4, 4);
    let view = |id| {
        activation_view_1d(
            &store,
            id,
            Some(4),
            device,
            || RuntimeError::ForwardContract,
            |_| RuntimeError::ForwardContract,
        )
        .map(|(_, width, bytes)| (width, bytes))
    };
    assert!(matches!(view(single), Ok((4, 16))));
    assert!(matches!(view(double), Err(RuntimeError::ForwardContract)));
    assert!(matches!(view(quad), Err(RuntimeError::ForwardContract)));
}

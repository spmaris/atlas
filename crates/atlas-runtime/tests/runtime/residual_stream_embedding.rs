use atlas_backend::{BackendError, DeviceMemoryOperation};
use atlas_backend_cpu::{
    ReferenceDeviceMemory, ReferenceFaultPlan, ReferenceOperation, ReleaseKind,
};
use atlas_core::{
    ActivationId, ExecutionContext, ExecutionTraceId, ResidualStreams, StoredDType, TokenId,
    TokenPosition,
};
use atlas_models::{
    ModelAdapter,
    synthetic::{SyntheticMoeAdapter, SyntheticMoeConfig},
};
use atlas_runtime::{
    ActivationStoreCapacity, DeviceStoreCapacity, HostStoreCapacity, OperationInput, Runtime,
    RuntimeDeviceCapacity, RuntimeError, SchedulerAction, SchedulerActionOutcome,
};

use atlas_testkit::ok;

use atlas_testkit::forward_fixture::*;

const HIDDEN: u64 = 8;
const ROW_BYTES: u64 = HIDDEN * 4;

fn context() -> ExecutionContext {
    ExecutionContext::new(
        ExecutionTraceId::new(6203),
        TokenId::new(3),
        TokenPosition::new(0),
    )
}

fn streams_runtime(
    streams: u32,
    faults: ReferenceFaultPlan,
) -> (tempfile::TempDir, Runtime<ReferenceDeviceMemory>) {
    let config = SyntheticMoeConfig::tiny();
    let (directory, checkpoint, _) = build_synthetic_checkpoint(&config);
    let plan = ok(SyntheticMoeAdapter.build_plan(&config, &checkpoint))
        .with_residual_streams(ok(ResidualStreams::new(streams)));
    let runtime = ok(Runtime::new(
        plan,
        checkpoint,
        HostStoreCapacity::new(65536),
        ok(RuntimeDeviceCapacity::new(
            DeviceStoreCapacity::new(65536),
            ActivationStoreCapacity::new(256),
        )),
        ReferenceDeviceMemory::with_reported_capacity_and_fault_plan(131_072, faults),
    ));
    (directory, runtime)
}

fn run_embedding(
    runtime: &mut Runtime<ReferenceDeviceMemory>,
) -> Result<SchedulerActionOutcome, RuntimeError> {
    let input = OperationInput::Token {
        execution: context(),
    };
    let mut outcome = None;
    for action in ok(runtime.next_actions(0, Some(input), None)) {
        match action {
            SchedulerAction::Execute { .. } => {
                outcome = Some(runtime.execute_embedding_scheduler_action(action)?);
            }
            other => {
                ok(runtime.execute_scheduler_action(other));
            }
        }
    }
    match outcome {
        Some(value) => Ok(value),
        None => panic!("no execute action was produced"),
    }
}

fn read_activation(runtime: &Runtime<ReferenceDeviceMemory>, id: ActivationId) -> Vec<u8> {
    let activation = match runtime.activation_store().activation(id) {
        Some(value) => value,
        None => panic!("activation {id:?} is not resident"),
    };
    let span = activation.span();
    ok(runtime.device_memory().read_allocation_bytes(
        activation.allocations()[span.allocation_index()].allocation(),
        span.offset(),
        span.length(),
    ))
}

fn single_stream_row() -> Vec<u8> {
    let (_directory, mut runtime) = streams_runtime(1, ReferenceFaultPlan::new());
    match ok(run_embedding(&mut runtime)) {
        SchedulerActionOutcome::Executed {
            activation,
            shape,
            byte_len,
            ..
        } => {
            assert_eq!(shape, [1, HIDDEN]);
            assert_eq!(byte_len, ROW_BYTES);
            read_activation(&runtime, activation)
        }
        other => panic!("unexpected outcome: {other:?}"),
    }
}

#[test]
fn multi_stream_embedding_replicates_the_row_bit_identically() {
    let expected_row = single_stream_row();
    assert_eq!(expected_row.len() as u64, ROW_BYTES);
    for streams in [2_u32, 4] {
        let (_directory, mut runtime) = streams_runtime(streams, ReferenceFaultPlan::new());
        let probe = runtime.device_memory().probe();
        let (activation, shape, byte_len) = match ok(run_embedding(&mut runtime)) {
            SchedulerActionOutcome::Executed {
                activation,
                logical_dtype: StoredDType::F32,
                shape,
                byte_len,
                ..
            } => (activation, shape, byte_len),
            other => panic!("unexpected outcome: {other:?}"),
        };
        let rows = u64::from(streams);
        assert_eq!(shape, [rows, HIDDEN]);
        assert_eq!(byte_len, rows * ROW_BYTES);
        let stored = match runtime.activation_store().activation(activation) {
            Some(value) => value,
            None => panic!("multi-stream activation was not committed"),
        };
        assert_eq!(stored.shape(), &[rows, HIDDEN]);
        assert_eq!(stored.byte_len(), rows * ROW_BYTES);
        assert_eq!(stored.allocations().len(), 1);
        assert_eq!(
            runtime.activation_store().resident_bytes(),
            rows * ROW_BYTES
        );
        assert_eq!(runtime.activation_store().reserved_bytes(), 0);
        let bytes = read_activation(&runtime, activation);
        assert_eq!(bytes.len() as u64, rows * ROW_BYTES);
        for (index, row) in bytes
            .as_chunks::<{ ROW_BYTES as usize }>()
            .0
            .iter()
            .enumerate()
        {
            assert_eq!(row, expected_row.as_slice(), "stream row {index}");
        }
        let timeline = ok(probe.timeline());
        let executions = timeline
            .iter()
            .filter(|event| event.operation() == ReferenceOperation::ExecuteEmbedding)
            .count();
        let last_execution = match timeline
            .iter()
            .rposition(|event| event.operation() == ReferenceOperation::ExecuteEmbedding)
        {
            Some(index) => index,
            None => panic!("no embedding execution was recorded"),
        };
        let synchronizations = timeline[last_execution..]
            .iter()
            .filter(|event| {
                event.operation() == ReferenceOperation::Memory(DeviceMemoryOperation::Synchronize)
            })
            .count();
        assert_eq!(executions as u64, rows);
        assert_eq!(synchronizations, 1);
    }
}

fn explicit_release_count(runtime: &Runtime<ReferenceDeviceMemory>) -> usize {
    ok(runtime.device_memory().probe().events())
        .into_iter()
        .filter(|event| {
            event.operation() == DeviceMemoryOperation::Release
                && event.release_kind() == Some(ReleaseKind::Explicit)
        })
        .count()
}

#[test]
fn execution_fault_on_the_kth_row_commits_nothing_and_releases_once() {
    for (streams, failing_row) in [(2_u32, 2_u64), (4, 3)] {
        let faults = ReferenceFaultPlan::new().fail_execute_embedding_on_call(failing_row);
        let (_directory, mut runtime) = streams_runtime(streams, faults);
        let result = run_embedding(&mut runtime);
        assert!(
            matches!(result, Err(RuntimeError::EmbeddingExecution { .. })),
            "streams {streams} row {failing_row}: {result:?}"
        );
        assert_eq!(runtime.activation_store().resident_bytes(), 0);
        assert_eq!(runtime.activation_store().reserved_bytes(), 0);
        assert_eq!(runtime.activation_store().quarantined_bytes(), 0);
        assert_eq!(
            runtime.activation_store().available_bytes(),
            runtime.activation_store().capacity().bytes()
        );
        assert!(
            runtime
                .activation_store()
                .activation(ActivationId::new(1))
                .is_none()
        );
        assert_eq!(explicit_release_count(&runtime), 1);
    }
}

#[test]
fn synchronize_fault_commits_nothing_and_releases_once() {
    let (_clean_directory, mut clean) = streams_runtime(4, ReferenceFaultPlan::new());
    let clean_probe = clean.device_memory().probe();
    ok(run_embedding(&mut clean));
    let waits = ok(clean_probe.timeline())
        .iter()
        .filter(|event| {
            event.operation() == ReferenceOperation::Memory(DeviceMemoryOperation::Synchronize)
        })
        .count() as u64;
    assert!(waits >= 1);
    let faults = ReferenceFaultPlan::new().fail_wait_on_call(waits);
    let (_directory, mut runtime) = streams_runtime(4, faults);
    let result = run_embedding(&mut runtime);
    assert!(
        matches!(result, Err(RuntimeError::EmbeddingSynchronize { .. })),
        "{result:?}"
    );
    assert_eq!(runtime.activation_store().resident_bytes(), 0);
    assert_eq!(runtime.activation_store().reserved_bytes(), 0);
    assert_eq!(runtime.activation_store().quarantined_bytes(), 0);
    assert_eq!(explicit_release_count(&runtime), 1);
}

#[test]
fn uncertain_release_after_a_row_fault_quarantines_every_stream_byte() {
    let faults = ReferenceFaultPlan::new()
        .fail_execute_embedding_on_call(3)
        .fail_release_on_call(1);
    let (_directory, mut runtime) = streams_runtime(4, faults);
    let result = run_embedding(&mut runtime);
    assert!(matches!(
        result,
        Err(RuntimeError::ActivationCleanup {
            primary,
            release: Some(release),
            ..
        }) if matches!(*primary, RuntimeError::EmbeddingExecution { .. })
            && matches!(*release, BackendError::ReferenceMemoryFault {
                operation: DeviceMemoryOperation::Release,
                call: 1,
            })
    ));
    assert_eq!(runtime.activation_store().resident_bytes(), 0);
    assert_eq!(runtime.activation_store().reserved_bytes(), 0);
    assert_eq!(
        runtime.activation_store().quarantined_bytes(),
        4 * ROW_BYTES
    );
    let fallbacks = ok(runtime.device_memory().probe().events())
        .into_iter()
        .filter(|event| event.release_kind() == Some(ReleaseKind::DropFallback))
        .count();
    assert_eq!(fallbacks, 1);
}

#[test]
fn capacity_is_checked_against_all_stream_bytes_before_allocation() {
    let config = SyntheticMoeConfig::tiny();
    let (_directory, checkpoint, _) = build_synthetic_checkpoint(&config);
    let plan = ok(SyntheticMoeAdapter.build_plan(&config, &checkpoint))
        .with_residual_streams(ok(ResidualStreams::new(4)));
    let mut runtime = ok(Runtime::new(
        plan,
        checkpoint,
        HostStoreCapacity::new(65536),
        ok(RuntimeDeviceCapacity::new(
            DeviceStoreCapacity::new(65536),
            // Three rows fit; four rows do not.
            ActivationStoreCapacity::new(ROW_BYTES * 3),
        )),
        ReferenceDeviceMemory::with_reported_capacity(131_072),
    ));
    let result = run_embedding(&mut runtime);
    assert!(
        matches!(
            result,
            Err(RuntimeError::InsufficientActivationCapacity {
                required,
                ..
            }) if required == 4 * ROW_BYTES
        ),
        "{result:?}"
    );
    assert_eq!(runtime.activation_store().reserved_bytes(), 0);
}

#[test]
fn forward_on_a_multi_stream_plan_fails_at_the_first_single_row_consumer() {
    let (_directory, mut runtime) = streams_runtime(2, ReferenceFaultPlan::new());
    let result = runtime.execute_single_token_forward(context());
    assert!(
        matches!(
            result,
            Err(RuntimeError::AttentionContract { operation: 1 })
        ),
        "{:?}",
        result.map(|outcome| outcome.selected_token())
    );
    assert_eq!(runtime.activation_store().resident_bytes(), 0);
    assert_eq!(runtime.activation_store().reserved_bytes(), 0);
    assert_eq!(runtime.activation_store().quarantined_bytes(), 0);
    assert_eq!(runtime.device_store().quarantined_bytes(), 0);
}

#[test]
fn single_stream_embedding_is_unchanged() {
    let (_directory, mut runtime) = streams_runtime(1, ReferenceFaultPlan::new());
    let probe = runtime.device_memory().probe();
    match ok(run_embedding(&mut runtime)) {
        SchedulerActionOutcome::Executed {
            shape, byte_len, ..
        } => {
            assert_eq!(shape, [1, HIDDEN]);
            assert_eq!(byte_len, ROW_BYTES);
        }
        other => panic!("unexpected outcome: {other:?}"),
    }
    let executions = ok(probe.timeline())
        .iter()
        .filter(|event| event.operation() == ReferenceOperation::ExecuteEmbedding)
        .count();
    assert_eq!(executions, 1);
}

use atlas_backend::DeviceMemoryOperation;
use atlas_backend_cpu::{
    ReferenceDeviceMemory, ReferenceFaultPlan, ReferenceOperation, ReleaseKind,
};
use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_core::*;
use atlas_runtime::*;

// Keep thread-local subscriber installation separate from callsite registration
// on other test threads in this integration-test binary.
use crate::TEST_LOCK;

struct CapturedEvent {
    message: String,
    fields: std::collections::BTreeMap<String, String>,
}

#[derive(Default)]
struct FieldVisitor {
    fields: std::collections::BTreeMap<String, String>,
}

impl tracing::field::Visit for FieldVisitor {
    fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
        self.fields
            .insert(field.name().to_owned(), format!("{value:?}"));
    }

    fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
        self.fields
            .insert(field.name().to_owned(), value.to_owned());
    }

    fn record_u64(&mut self, field: &tracing::field::Field, value: u64) {
        self.fields
            .insert(field.name().to_owned(), value.to_string());
    }
}

#[derive(Clone)]
struct CaptureLayer {
    sink: std::sync::Arc<std::sync::Mutex<Vec<CapturedEvent>>>,
}

impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for CaptureLayer {
    fn on_event(
        &self,
        event: &tracing::Event<'_>,
        _context: tracing_subscriber::layer::Context<'_, S>,
    ) {
        let mut visitor = FieldVisitor::default();
        event.record(&mut visitor);
        let message = visitor.fields.remove("message").unwrap_or_default();
        match self.sink.lock() {
            Ok(mut events) => events.push(CapturedEvent {
                message,
                fields: visitor.fields,
            }),
            Err(error) => panic!("diagnostic capture is poisoned: {error:?}"),
        }
    }
}

fn capture_diagnostics<T>(body: impl FnOnce() -> T) -> (T, Vec<CapturedEvent>) {
    use tracing_subscriber::layer::SubscriberExt;

    let sink = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let subscriber = tracing_subscriber::registry().with(CaptureLayer {
        sink: std::sync::Arc::clone(&sink),
    });
    let value = tracing::subscriber::with_default(subscriber, body);
    let events = match std::sync::Arc::try_unwrap(sink) {
        Ok(mutex) => match mutex.into_inner() {
            Ok(events) => events,
            Err(error) => panic!("diagnostic capture is poisoned: {error:?}"),
        },
        Err(_) => panic!("diagnostic capture outlived subscriber"),
    };
    (value, events)
}

fn captured_field<'a>(event: &'a CapturedEvent, name: &str) -> &'a str {
    match event.fields.get(name) {
        Some(value) => value,
        None => panic!("missing captured field {name:?} on {:?}", event.message),
    }
}

use atlas_testkit::ok;
fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|v| v.to_le_bytes()).collect()
}
fn context(position: u64) -> ExecutionContext {
    ExecutionContext::new(
        ExecutionTraceId::new(77),
        TokenId::new(0),
        TokenPosition::new(position),
    )
}
fn fixture(
    capacity: u64,
    faults: ReferenceFaultPlan,
) -> (tempfile::TempDir, Runtime<ReferenceDeviceMemory>) {
    let dir = ok(tempfile::tempdir());
    let path = dir.path().join("tiny.safetensors");
    let header = br#"{"embedding":{"dtype":"F32","shape":[1,3],"data_offsets":[0,12]},"head":{"dtype":"F32","shape":[2,3],"data_offsets":[12,36]}}"#;
    let mut data = (header.len() as u64).to_le_bytes().to_vec();
    data.extend_from_slice(header);
    data.extend(bytes(&[2., -1., 0.5, 1., 2., 4., -2., 3., 8.]));
    ok(std::fs::write(&path, data));
    let checkpoint = ok(CheckpointIndex::open(CheckpointSource::SingleFile(path)));
    let plan = ok(ModelPlan::new(
        "linear",
        vec![
            TensorSpec::new(
                TensorId::new(1),
                "embedding",
                vec![1, 3],
                StoredDType::F32,
                None,
            ),
            TensorSpec::new(TensorId::new(2), "head", vec![2, 3], StoredDType::F32, None),
        ],
        vec![
            WeightGroup::new(
                WeightGroupId::new(1),
                WeightGroupKind::Embedding,
                vec![WeightGroupMember::new(TensorId::new(1), TensorRole::Weight)],
            ),
            WeightGroup::new(
                WeightGroupId::new(2),
                WeightGroupKind::LanguageModelHead,
                vec![WeightGroupMember::new(TensorId::new(2), TensorRole::Weight)],
            ),
        ],
        vec![
            Operation::new(OperationKind::Embedding, vec![WeightGroupId::new(1)]),
            Operation::new(
                OperationKind::LanguageModelHead,
                vec![WeightGroupId::new(2)],
            ),
        ],
    ));
    let runtime = ok(Runtime::new(
        plan,
        checkpoint,
        HostStoreCapacity::new(36),
        ok(RuntimeDeviceCapacity::new(
            DeviceStoreCapacity::new(36),
            ActivationStoreCapacity::new(capacity),
        )),
        ReferenceDeviceMemory::with_reported_capacity_and_fault_plan(36 + capacity, faults),
    ));
    (dir, runtime)
}
fn embed(runtime: &mut Runtime<ReferenceDeviceMemory>) -> ActivationId {
    let actions = ok(runtime.next_actions(
        0,
        Some(OperationInput::Token {
            execution: context(0),
        }),
        None,
    ));
    let mut id = None;
    for action in actions {
        if let SchedulerActionOutcome::Executed { activation, .. } =
            ok(runtime.execute_embedding_scheduler_action(action))
        {
            id = Some(activation);
        }
    }
    match id {
        Some(id) => id,
        None => panic!("no embedding"),
    }
}
fn head(
    runtime: &mut Runtime<ReferenceDeviceMemory>,
    input: ActivationId,
) -> Result<SchedulerActionOutcome, RuntimeError> {
    let actions = ok(runtime.next_actions(
        1,
        Some(OperationInput::Activation {
            execution: context(0),
            activation: input,
        }),
        None,
    ));
    let mut out = None;
    for action in actions {
        out = Some(runtime.execute_linear_scheduler_action(action)?);
    }
    match out {
        Some(v) => Ok(v),
        None => panic!("no actions"),
    }
}
fn read(runtime: &Runtime<ReferenceDeviceMemory>, id: ActivationId) -> Vec<u8> {
    let a = runtime
        .activation_store()
        .activation(id)
        .expect("activation");
    ok(runtime.device_memory().read_allocation_bytes(
        a.allocations()[a.span().allocation_index()].allocation(),
        a.span().offset(),
        a.span().length(),
    ))
}

#[test]
fn embedding_to_head_publishes_exact_logits_and_preserves_inputs() {
    let _guard = ok(TEST_LOCK.lock());
    let (_dir, mut r) = fixture(20, ReferenceFaultPlan::new());
    let input = embed(&mut r);
    let output = match ok(head(&mut r, input)) {
        SchedulerActionOutcome::Executed {
            activation,
            shape,
            byte_len,
            ..
        } => {
            assert_eq!(shape, [1, 2]);
            assert_eq!(byte_len, 8);
            activation
        }
        other => panic!("{other:?}"),
    };
    assert_eq!(read(&r, output), bytes(&[2., -3.]));
    assert_eq!(read(&r, input), bytes(&[2., -1., 0.5]));
    assert_eq!(r.activation_store().resident_bytes(), 20);
    ok(r.evict_activation(output));
    assert_eq!(r.activation_store().resident_bytes(), 12);
    ok(head(&mut r, input));
}

#[test]
fn capacity_refusal_precedes_linear_backend_work_and_preserves_input() {
    let _guard = ok(TEST_LOCK.lock());
    let (_dir, mut r) = fixture(19, ReferenceFaultPlan::new());
    let input = embed(&mut r);
    let actions = ok(r.next_actions(
        1,
        Some(OperationInput::Activation {
            execution: context(0),
            activation: input,
        }),
        None,
    ));
    for action in actions
        .into_iter()
        .filter(|a| !matches!(a, SchedulerAction::Execute { .. }))
    {
        ok(r.execute_linear_scheduler_action(action));
    }
    let probe = r.device_memory().probe();
    let before = ok(probe.timeline()).len();
    assert!(matches!(
        head(&mut r, input),
        Err(RuntimeError::InsufficientActivationCapacity {
            required: 8,
            available: 7
        })
    ));
    assert_eq!(ok(probe.timeline()).len(), before);
    assert_eq!(read(&r, input), bytes(&[2., -1., 0.5]));
    assert_eq!(r.activation_store().reserved_bytes(), 0);
}

fn linear_wait_call() -> u64 {
    let (_dir, mut r) = fixture(20, ReferenceFaultPlan::new());
    let input = embed(&mut r);
    ok(head(&mut r, input));
    let (mut launched, mut waits) = (false, 0);
    for event in ok(r.device_memory().probe().timeline()) {
        launched |= event.operation() == ReferenceOperation::ExecuteLinear;
        if event.operation() == ReferenceOperation::Memory(DeviceMemoryOperation::Synchronize) {
            waits += 1;
            if launched {
                return waits;
            }
        }
    }
    panic!("no wait follows the linear launch");
}

#[test]
fn allocation_execution_and_sync_failures_preserve_input_weights_and_publish_nothing() {
    let _guard = ok(TEST_LOCK.lock());
    for faults in [
        ReferenceFaultPlan::new().fail_allocate_on_call(4),
        ReferenceFaultPlan::new().fail_execute_linear_on_call(1),
        ReferenceFaultPlan::new().fail_wait_on_call(linear_wait_call()),
        ReferenceFaultPlan::new()
            .fail_execute_linear_on_call(1)
            .fail_release_on_call(1),
    ] {
        let (_dir, mut r) = fixture(20, faults);
        let input = embed(&mut r);
        let probe = r.device_memory().probe();
        assert!(head(&mut r, input).is_err());
        assert_eq!(read(&r, input), bytes(&[2., -1., 0.5]));
        assert!(r.device_store().group(WeightGroupId::new(2)).is_some());
        assert_eq!(r.activation_store().resident_bytes(), 12);
        assert_eq!(r.activation_store().reserved_bytes(), 0);
        assert!(
            r.activation_store()
                .activation(ActivationId::new(2))
                .is_none()
        );
        let timeline = ok(probe.timeline());
        let releases: Vec<_> = timeline
            .iter()
            .filter(|e| {
                e.operation() == ReferenceOperation::Memory(DeviceMemoryOperation::Release)
                    && e.release_kind() == Some(ReleaseKind::Explicit)
            })
            .collect();
        assert!(releases.len() <= 1);
        if faults
            == ReferenceFaultPlan::new()
                .fail_execute_linear_on_call(1)
                .fail_release_on_call(1)
        {
            assert_eq!(r.activation_store().quarantined_bytes(), 8);
            assert_eq!(r.activation_store().available_bytes(), 0);
        }
    }
}

#[test]
fn unknown_input_is_rejected_before_output_allocation() {
    let _guard = ok(TEST_LOCK.lock());
    let (_dir, mut r) = fixture(20, ReferenceFaultPlan::new());
    assert!(head(&mut r, ActivationId::new(999)).is_err());
    assert_eq!(r.activation_store().resident_bytes(), 0);
    assert_eq!(r.activation_store().reserved_bytes(), 0);
}

#[test]
fn linear_events_preserve_positions_and_emit_one_terminal_result_per_attempt() {
    let _guard = ok(TEST_LOCK.lock());
    let (_dir, mut r) = fixture(28, ReferenceFaultPlan::new());
    let input = embed(&mut r);
    let (_result, events) = capture_diagnostics(|| {
        for position in [0, 4, 9] {
            let actions = ok(r.next_actions(
                1,
                Some(OperationInput::Activation {
                    execution: context(position),
                    activation: input,
                }),
                None,
            ));
            for action in actions {
                let _outcome = r.execute_linear_scheduler_action(action);
            }
        }
    });
    let terminal: Vec<_> = events
        .iter()
        .filter(|e| {
            e.message == "linear execution completed" || e.message == "linear execution failed"
        })
        .collect();
    assert_eq!(terminal.len(), 3);
    for (event, position) in terminal.iter().zip(["0", "4", "9"]) {
        assert_eq!(captured_field(event, "execution_trace_id"), "77");
        assert_eq!(captured_field(event, "token_position"), position);
        assert_eq!(captured_field(event, "operation_index"), "1");
        assert_eq!(captured_field(event, "token_id"), "0");
    }
    assert_eq!(terminal[0].message, "linear execution completed");
    assert_eq!(captured_field(terminal[0], "group_id"), "2");
    assert_eq!(captured_field(terminal[0], "tensor_id"), "2");
    assert_eq!(captured_field(terminal[0], "input_activation_id"), "1");
    assert_eq!(captured_field(terminal[0], "input_features"), "3");
    assert_eq!(captured_field(terminal[0], "output_features"), "2");
    assert_eq!(terminal[1].message, "linear execution completed");
    assert_eq!(terminal[2].message, "linear execution failed");
    for event in events
        .iter()
        .filter(|e| e.fields.contains_key("group_id") && e.message != "linear execution completed")
    {
        assert_eq!(captured_field(event, "execution_trace_id"), "77");
        assert_eq!(captured_field(event, "token_position"), "0");
        assert_eq!(captured_field(event, "operation_index"), "1");
    }
}

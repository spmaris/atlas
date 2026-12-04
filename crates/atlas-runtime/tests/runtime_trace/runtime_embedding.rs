use std::fs;

use atlas_backend::{BackendError, DeviceMemoryOperation};
use atlas_backend_cpu::{
    ReferenceDeviceMemory, ReferenceFaultPlan, ReferenceOperation, ReleaseKind,
};
use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_core::{
    ActivationId, ModelPlan, Operation, OperationKind, StoredDType, TensorId, TensorRole,
    TensorSpec, TokenId, WeightGroup, WeightGroupId, WeightGroupKind, WeightGroupMember,
};
use atlas_runtime::{
    ActivationStoreCapacity, DeviceStoreCapacity, HostStoreCapacity, OperationInput, Runtime,
    RuntimeDeviceCapacity, RuntimeError, SchedulerAction, SchedulerActionOutcome,
};

// Serialize scoped subscriber capture with callsite registration in this binary.
use crate::TEST_LOCK;

use atlas_testkit::ok as require_ok;

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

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

fn embedding_runtime(
    activation_capacity: u64,
) -> (
    tempfile::TempDir,
    Runtime<ReferenceDeviceMemory>,
    WeightGroupId,
) {
    embedding_runtime_with_faults(activation_capacity, ReferenceFaultPlan::new())
}

fn embedding_runtime_with_faults(
    activation_capacity: u64,
    faults: ReferenceFaultPlan,
) -> (
    tempfile::TempDir,
    Runtime<ReferenceDeviceMemory>,
    WeightGroupId,
) {
    let directory = require_ok(tempfile::tempdir());
    let path = directory.path().join("embedding.safetensors");
    let values = [1.0_f32, 2.0, -3.5, 4.25, 5.0, 6.5];
    let payload = f32_bytes(&values);
    let header = br#"{"embedding.weight":{"dtype":"F32","shape":[3,2],"data_offsets":[0,24]}}"#;
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header);
    bytes.extend_from_slice(&payload);
    require_ok(fs::write(&path, bytes));
    let checkpoint = require_ok(CheckpointIndex::open(CheckpointSource::SingleFile(path)));
    let tensor = TensorId::from_name("embedding.weight");
    let group = WeightGroupId::new(7);
    let plan = require_ok(ModelPlan::new(
        "embedding-runtime",
        vec![TensorSpec::new(
            tensor,
            "embedding.weight",
            vec![3, 2],
            StoredDType::F32,
            None,
        )],
        vec![WeightGroup::new(
            group,
            WeightGroupKind::Embedding,
            vec![WeightGroupMember::new(tensor, TensorRole::Weight)],
        )],
        vec![Operation::new(OperationKind::Embedding, vec![group])],
    ));
    let capacity = require_ok(RuntimeDeviceCapacity::new(
        DeviceStoreCapacity::new(24),
        ActivationStoreCapacity::new(activation_capacity),
    ));
    let backend = ReferenceDeviceMemory::with_reported_capacity_and_fault_plan(
        24 + activation_capacity,
        faults,
    );
    let runtime = require_ok(Runtime::new(
        plan,
        checkpoint,
        HostStoreCapacity::new(24),
        capacity,
        backend,
    ));
    (directory, runtime, group)
}

fn validation_runtime(
    shape: Vec<u64>,
    dtype: StoredDType,
    role: TensorRole,
    group_kind: WeightGroupKind,
    tensor_count: usize,
    operation_group_count: usize,
) -> (
    tempfile::TempDir,
    Runtime<ReferenceDeviceMemory>,
    WeightGroupId,
) {
    let directory = require_ok(tempfile::tempdir());
    let path = directory.path().join("validation.safetensors");
    let dtype_name = match dtype {
        StoredDType::F32 => "F32",
        StoredDType::Bf16 => "BF16",
        StoredDType::U8 => "U8",
        other => panic!("unsupported validation fixture dtype: {other:?}"),
    };
    let element_bytes = match dtype {
        StoredDType::F32 => 4,
        StoredDType::Bf16 => 2,
        StoredDType::U8 => 1,
        other => panic!("unsupported validation fixture dtype: {other:?}"),
    };
    let tensor_bytes = shape.iter().copied().product::<u64>() * element_bytes;
    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    let mut tensors = Vec::new();
    let mut members = Vec::new();
    let mut offset = 0_u64;
    for index in 0..tensor_count {
        let name = format!("embedding.{index}.weight");
        let tensor = TensorId::from_name(&name);
        header.insert(
            name.clone(),
            serde_json::json!({
                "dtype": dtype_name,
                "shape": shape,
                "data_offsets": [offset, offset + tensor_bytes]
            }),
        );
        offset += tensor_bytes;
        payload.extend(std::iter::repeat_n(
            0_u8,
            usize::try_from(tensor_bytes).unwrap_or(usize::MAX),
        ));
        tensors.push(TensorSpec::new(tensor, name, shape.clone(), dtype, None));
        members.push(WeightGroupMember::new(tensor, role));
    }
    let header = require_ok(serde_json::to_vec(&header));
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(&header);
    bytes.extend_from_slice(&payload);
    require_ok(fs::write(&path, bytes));
    let checkpoint = require_ok(CheckpointIndex::open(CheckpointSource::SingleFile(path)));
    let group = WeightGroupId::new(7);
    let mut groups = vec![WeightGroup::new(group, group_kind.clone(), members.clone())];
    let mut operation_groups = Vec::new();
    if operation_group_count >= 1 {
        operation_groups.push(group);
    }
    if operation_group_count >= 2 {
        let second = WeightGroupId::new(8);
        groups.push(WeightGroup::new(second, group_kind, members));
        operation_groups.push(second);
    }
    let plan = require_ok(ModelPlan::new(
        "embedding-validation",
        tensors,
        groups,
        vec![Operation::new(OperationKind::Embedding, operation_groups)],
    ));
    let weight_capacity = tensor_bytes
        .saturating_mul(u64::try_from(tensor_count).unwrap_or(u64::MAX))
        .saturating_mul(u64::try_from(operation_group_count.max(1)).unwrap_or(u64::MAX));
    let capacity = require_ok(RuntimeDeviceCapacity::new(
        DeviceStoreCapacity::new(weight_capacity),
        ActivationStoreCapacity::new(64),
    ));
    let runtime = require_ok(Runtime::new(
        plan,
        checkpoint,
        HostStoreCapacity::new(weight_capacity),
        capacity,
        ReferenceDeviceMemory::with_reported_capacity(weight_capacity.saturating_add(64)),
    ));
    (directory, runtime, group)
}

fn stage_embedding_weights(runtime: &mut Runtime<ReferenceDeviceMemory>) {
    let input = OperationInput::Token {
        execution: atlas_core::ExecutionContext::new(
            atlas_core::ExecutionTraceId::new(1),
            TokenId::new(1),
            atlas_core::TokenPosition::new(0),
        ),
    };
    let actions = require_ok(runtime.next_actions(0, Some(input), None));
    for action in actions {
        if matches!(action, SchedulerAction::Execute { .. }) {
            continue;
        }
        require_ok(runtime.execute_scheduler_action(action));
    }
}

#[test]
fn runtime_executes_one_embedding_and_publishes_exact_f32_activation() {
    let _guard = require_ok(TEST_LOCK.lock());
    let (_directory, mut runtime, group) = embedding_runtime(8);
    let input = OperationInput::Token {
        execution: atlas_core::ExecutionContext::new(
            atlas_core::ExecutionTraceId::new(1),
            TokenId::new(1),
            atlas_core::TokenPosition::new(0),
        ),
    };
    let actions = require_ok(runtime.next_actions(0, Some(input), None));
    let mut execution = None;
    for action in actions {
        let outcome = require_ok(runtime.execute_embedding_scheduler_action(action));
        if matches!(outcome, SchedulerActionOutcome::Executed { .. }) {
            execution = Some(outcome);
        }
    }
    let activation = match execution {
        Some(SchedulerActionOutcome::Executed {
            operation_index: 0,
            activation,
            logical_dtype: StoredDType::F32,
            shape: [1, 2],
            byte_len: 8,
        }) => activation,
        other => panic!("unexpected execution outcome: {other:?}"),
    };
    assert_eq!(activation, ActivationId::new(1));

    let stored = match runtime.activation_store().activation(activation) {
        Some(value) => value,
        None => panic!("completed activation was not published"),
    };
    let span = stored.span();
    let allocation = match stored.allocations().get(span.allocation_index()) {
        Some(value) => value.allocation(),
        None => panic!("activation allocation is missing"),
    };
    assert_eq!(
        require_ok(runtime.device_memory().read_allocation_bytes(
            allocation,
            span.offset(),
            span.length(),
        )),
        f32_bytes(&[-3.5, 4.25])
    );
    assert!(runtime.device_store().group(group).is_some());

    let evicted = require_ok(runtime.evict_activation(activation));
    assert_eq!(evicted.activation(), activation);
    assert_eq!(evicted.bytes(), 8);
    assert!(runtime.activation_store().activation(activation).is_none());
}

#[test]
fn embedding_success_observation_contains_execution_and_commit_context() {
    let _guard = require_ok(TEST_LOCK.lock());
    let (_directory, mut runtime, _) = embedding_runtime(8);
    stage_embedding_weights(&mut runtime);
    let (result, events) = capture_diagnostics(|| {
        runtime.execute_embedding_scheduler_action(SchedulerAction::Execute {
            operation_index: 0,
            input: OperationInput::Token {
                execution: atlas_core::ExecutionContext::new(
                    atlas_core::ExecutionTraceId::new(1),
                    TokenId::new(1),
                    atlas_core::TokenPosition::new(0),
                ),
            },
        })
    });
    assert!(matches!(
        require_ok(result),
        SchedulerActionOutcome::Executed { .. }
    ));
    let execute = match events
        .iter()
        .find(|event| event.message == "executing embedding lookup")
    {
        Some(value) => value,
        None => panic!("execution event was not captured"),
    };
    assert_eq!(captured_field(execute, "operation_index"), "0");
    assert_eq!(captured_field(execute, "token_id"), "1");
    assert_eq!(captured_field(execute, "execution_trace_id"), "1");
    assert_eq!(captured_field(execute, "token_position"), "0");
    assert_eq!(captured_field(execute, "group_id"), "7");
    assert_eq!(captured_field(execute, "backend_kind"), "cpu");
    assert_eq!(captured_field(execute, "device_ordinal"), "0");
    assert_eq!(captured_field(execute, "weight_dtype"), "F32");
    assert_eq!(captured_field(execute, "output_dtype"), "F32");
    assert_eq!(captured_field(execute, "vocabulary"), "3");
    assert_eq!(captured_field(execute, "hidden_size"), "2");
    assert_eq!(captured_field(execute, "output_bytes"), "8");
    assert_eq!(captured_field(execute, "phase"), "execute");
    let commit = match events
        .iter()
        .find(|event| event.message == "published embedding activation")
    {
        Some(value) => value,
        None => panic!("commit event was not captured"),
    };
    assert_eq!(captured_field(commit, "activation_id"), "1");
    assert_eq!(captured_field(commit, "phase"), "commit");
    assert_eq!(captured_field(commit, "result"), "completed");
    assert!(
        captured_field(commit, "elapsed_microseconds")
            .parse::<u64>()
            .is_ok()
    );
}

#[test]
fn embedding_validation_rejects_plan_contract_violations_before_backend_work() {
    let _guard = require_ok(TEST_LOCK.lock());
    let cases = [
        (
            validation_runtime(
                vec![3, 2],
                StoredDType::F32,
                TensorRole::Weight,
                WeightGroupKind::Embedding,
                1,
                0,
            ),
            "group-count",
        ),
        (
            validation_runtime(
                vec![3, 2],
                StoredDType::F32,
                TensorRole::Weight,
                WeightGroupKind::Embedding,
                1,
                2,
            ),
            "group-count",
        ),
        (
            validation_runtime(
                vec![3, 2],
                StoredDType::F32,
                TensorRole::Weight,
                WeightGroupKind::Attention { layer: 0 },
                1,
                1,
            ),
            "group-kind",
        ),
        (
            validation_runtime(
                vec![3, 2],
                StoredDType::F32,
                TensorRole::Auxiliary,
                WeightGroupKind::Embedding,
                1,
                1,
            ),
            "tensor-role",
        ),
        (
            validation_runtime(
                vec![3, 2],
                StoredDType::F32,
                TensorRole::Weight,
                WeightGroupKind::Embedding,
                2,
                1,
            ),
            "tensor-count",
        ),
        (
            validation_runtime(
                vec![6],
                StoredDType::F32,
                TensorRole::Weight,
                WeightGroupKind::Embedding,
                1,
                1,
            ),
            "rank",
        ),
        (
            validation_runtime(
                vec![3, 2],
                StoredDType::U8,
                TensorRole::Weight,
                WeightGroupKind::Embedding,
                1,
                1,
            ),
            "dtype",
        ),
    ];
    for ((directory, mut runtime, _), expected) in cases {
        let probe = runtime.device_memory().probe();
        let result = runtime.execute_embedding_scheduler_action(SchedulerAction::Execute {
            operation_index: 0,
            input: OperationInput::Token {
                execution: atlas_core::ExecutionContext::new(
                    atlas_core::ExecutionTraceId::new(1),
                    TokenId::new(0),
                    atlas_core::TokenPosition::new(0),
                ),
            },
        });
        match expected {
            "group-count" => assert!(matches!(
                result,
                Err(RuntimeError::EmbeddingGroupCount { .. })
            )),
            "group-kind" => assert!(matches!(
                result,
                Err(RuntimeError::EmbeddingGroupKind { .. })
            )),
            "tensor-role" => assert!(matches!(
                result,
                Err(RuntimeError::EmbeddingTensorRole { .. })
            )),
            "tensor-count" => assert!(matches!(
                result,
                Err(RuntimeError::EmbeddingTensorCount { .. })
            )),
            "rank" => assert!(matches!(
                result,
                Err(RuntimeError::EmbeddingTensorRank { .. })
            )),
            "dtype" => assert!(matches!(
                result,
                Err(RuntimeError::EmbeddingTensorDType { .. })
            )),
            other => panic!("unknown validation case {other}"),
        }
        assert!(require_ok(probe.timeline()).is_empty());
        drop(runtime);
        drop(directory);
    }
}

#[test]
fn embedding_validation_nonresident_and_token_bounds_precede_backend_execution() {
    let _guard = require_ok(TEST_LOCK.lock());
    let (_directory, mut runtime, group) = embedding_runtime(8);
    let probe = runtime.device_memory().probe();
    assert!(matches!(
        runtime.execute_embedding_scheduler_action(SchedulerAction::Execute {
            operation_index: 0,
            input: OperationInput::Token {
                execution: atlas_core::ExecutionContext::new(
                    atlas_core::ExecutionTraceId::new(1),
                    TokenId::new(0),
                    atlas_core::TokenPosition::new(0)
                )
            },
        }),
        Err(RuntimeError::DeviceStateNotReady { .. })
    ));
    assert!(require_ok(probe.timeline()).is_empty());
    stage_embedding_weights(&mut runtime);
    let before = require_ok(probe.timeline()).len();
    assert!(matches!(
        runtime.execute_embedding_scheduler_action(SchedulerAction::Execute {
            operation_index: 0,
            input: OperationInput::Token {
                execution: atlas_core::ExecutionContext::new(
                    atlas_core::ExecutionTraceId::new(1),
                    TokenId::new(3),
                    atlas_core::TokenPosition::new(0)
                )
            },
        }),
        Err(RuntimeError::EmbeddingTokenOutOfBounds { .. })
    ));
    assert_eq!(require_ok(probe.timeline()).len(), before);
    assert!(runtime.host_store().group(group).is_some());
    assert!(runtime.device_store().group(group).is_some());
}

#[test]
fn activation_capacity_refusal_does_no_backend_work_and_is_retriable() {
    let _guard = require_ok(TEST_LOCK.lock());
    let (_directory, mut runtime, group) = embedding_runtime(4);
    stage_embedding_weights(&mut runtime);
    let probe = runtime.device_memory().probe();
    let before = require_ok(probe.timeline()).len();

    let (result, diagnostics) = capture_diagnostics(|| {
        runtime.execute_embedding_scheduler_action(SchedulerAction::Execute {
            operation_index: 0,
            input: OperationInput::Token {
                execution: atlas_core::ExecutionContext::new(
                    atlas_core::ExecutionTraceId::new(1),
                    TokenId::new(1),
                    atlas_core::TokenPosition::new(0),
                ),
            },
        })
    });

    assert!(matches!(
        result,
        Err(RuntimeError::InsufficientActivationCapacity {
            required: 8,
            available: 4,
        })
    ));
    assert_eq!(require_ok(probe.timeline()).len(), before);
    assert_eq!(runtime.activation_store().resident_bytes(), 0);
    assert_eq!(runtime.activation_store().reserved_bytes(), 0);
    assert!(runtime.device_store().group(group).is_some());
    let refused = match diagnostics
        .iter()
        .find(|event| event.message == "embedding activation capacity refused")
    {
        Some(value) => value,
        None => panic!("activation capacity diagnostic was not captured"),
    };
    assert_eq!(captured_field(refused, "operation_index"), "0");
    assert_eq!(captured_field(refused, "token_id"), "1");
    assert_eq!(captured_field(refused, "requested_bytes"), "8");
    assert_eq!(captured_field(refused, "available_bytes"), "4");
    assert_eq!(captured_field(refused, "phase"), "reserve");
    assert_eq!(captured_field(refused, "result"), "refused");
}

#[test]
fn embedding_failure_output_allocation_cancels_prior_reservation_without_release() {
    let _guard = require_ok(TEST_LOCK.lock());
    let faults = ReferenceFaultPlan::new().fail_allocate_on_call(2);
    let (_directory, mut runtime, group) = embedding_runtime_with_faults(8, faults);
    stage_embedding_weights(&mut runtime);
    let probe = runtime.device_memory().probe();

    let result = runtime.execute_embedding_scheduler_action(SchedulerAction::Execute {
        operation_index: 0,
        input: OperationInput::Token {
            execution: atlas_core::ExecutionContext::new(
                atlas_core::ExecutionTraceId::new(1),
                TokenId::new(1),
                atlas_core::TokenPosition::new(0),
            ),
        },
    });

    assert!(matches!(
        result,
        Err(RuntimeError::ActivationAllocation {
            activation,
            source: BackendError::ReferenceMemoryFault {
                operation: DeviceMemoryOperation::Allocate,
                call: 2,
            },
        }) if activation == ActivationId::new(1)
    ));
    assert_eq!(runtime.activation_store().reserved_bytes(), 0);
    assert_eq!(runtime.activation_store().resident_bytes(), 0);
    assert_eq!(runtime.activation_store().available_bytes(), 8);
    assert!(
        runtime
            .activation_store()
            .activation(ActivationId::new(1))
            .is_none()
    );
    assert!(runtime.host_store().group(group).is_some());
    assert!(runtime.device_store().group(group).is_some());
    assert!(matches!(
        runtime.residency_state(group),
        Some(state) if state.host() == atlas_runtime::TierState::Resident
            && state.device() == atlas_runtime::TierState::Resident
    ));
    let events = require_ok(probe.timeline());
    assert!(events.iter().any(|event| {
        event.operation() == ReferenceOperation::Memory(DeviceMemoryOperation::Allocate)
            && event.outcome() == atlas_backend_cpu::DeviceMemoryOutcome::Failed
            && event.byte_len() == 8
    }));
    assert_eq!(
        events
            .iter()
            .filter(|event| {
                event.operation() == ReferenceOperation::Memory(DeviceMemoryOperation::Release)
                    && event.allocation().map(|serial| serial.value()) == Some(2)
            })
            .count(),
        0
    );
}

fn embedding_wait_call() -> u64 {
    let (_directory, mut runtime, _group) =
        embedding_runtime_with_faults(8, ReferenceFaultPlan::new());
    stage_embedding_weights(&mut runtime);
    require_ok(runtime.device_memory().probe().events())
        .iter()
        .filter(|event| event.operation() == DeviceMemoryOperation::Synchronize)
        .count() as u64
        + 1
}

#[test]
fn execute_and_sync_failures_cleanup_output_without_touching_resident_weights() {
    let _guard = require_ok(TEST_LOCK.lock());
    for (faults, execution_failure) in [
        (
            ReferenceFaultPlan::new().fail_execute_embedding_on_call(1),
            true,
        ),
        (
            ReferenceFaultPlan::new().fail_wait_on_call(embedding_wait_call()),
            false,
        ),
    ] {
        let (_directory, mut runtime, group) = embedding_runtime_with_faults(8, faults);
        stage_embedding_weights(&mut runtime);
        let result = runtime.execute_embedding_scheduler_action(SchedulerAction::Execute {
            operation_index: 0,
            input: OperationInput::Token {
                execution: atlas_core::ExecutionContext::new(
                    atlas_core::ExecutionTraceId::new(1),
                    TokenId::new(1),
                    atlas_core::TokenPosition::new(0),
                ),
            },
        });

        if execution_failure {
            assert!(matches!(
                result,
                Err(RuntimeError::EmbeddingExecution { .. })
            ));
        } else {
            assert!(matches!(
                result,
                Err(RuntimeError::EmbeddingSynchronize { .. })
            ));
        }
        assert_eq!(runtime.activation_store().resident_bytes(), 0);
        assert_eq!(runtime.activation_store().reserved_bytes(), 0);
        assert_eq!(runtime.activation_store().available_bytes(), 8);
        assert!(runtime.device_store().group(group).is_some());
    }
}

#[test]
fn cleanup_release_failure_preserves_primary_and_quarantines_activation_capacity() {
    let _guard = require_ok(TEST_LOCK.lock());
    let faults = ReferenceFaultPlan::new()
        .fail_execute_embedding_on_call(1)
        .fail_release_on_call(1);
    let (_directory, mut runtime, group) = embedding_runtime_with_faults(8, faults);
    stage_embedding_weights(&mut runtime);
    let probe = runtime.device_memory().probe();

    let result = runtime.execute_embedding_scheduler_action(SchedulerAction::Execute {
        operation_index: 0,
        input: OperationInput::Token {
            execution: atlas_core::ExecutionContext::new(
                atlas_core::ExecutionTraceId::new(1),
                TokenId::new(1),
                atlas_core::TokenPosition::new(0),
            ),
        },
    });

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
    assert_eq!(runtime.activation_store().quarantined_bytes(), 8);
    assert_eq!(runtime.activation_store().available_bytes(), 0);
    assert!(runtime.device_store().group(group).is_some());
    let fallback_releases = require_ok(probe.events())
        .into_iter()
        .filter(|event| event.release_kind() == Some(ReleaseKind::DropFallback))
        .count();
    assert_eq!(fallback_releases, 1);
}

#[test]
fn embedding_cleanup_sync_and_release_failures_preserve_primary_and_quarantine() {
    let _guard = require_ok(TEST_LOCK.lock());
    let faults = ReferenceFaultPlan::new()
        .fail_wait_on_call(embedding_wait_call())
        .fail_release_on_call(1);
    let (_directory, mut runtime, group) = embedding_runtime_with_faults(8, faults);
    stage_embedding_weights(&mut runtime);
    let probe = runtime.device_memory().probe();

    let (result, diagnostics) = capture_diagnostics(|| {
        runtime.execute_embedding_scheduler_action(SchedulerAction::Execute {
            operation_index: 0,
            input: OperationInput::Token {
                execution: atlas_core::ExecutionContext::new(
                    atlas_core::ExecutionTraceId::new(1),
                    TokenId::new(1),
                    atlas_core::TokenPosition::new(0),
                ),
            },
        })
    });

    assert!(matches!(
        result,
        Err(RuntimeError::ActivationCleanup {
            primary,
            release: Some(release),
            additional_release_failures: 0,
            ..
        }) if matches!(*primary, RuntimeError::EmbeddingSynchronize { .. })
            && matches!(*release, BackendError::ReferenceMemoryFault {
                operation: DeviceMemoryOperation::Release,
                call: 1,
            })
    ));
    assert!(
        runtime
            .activation_store()
            .activation(ActivationId::new(1))
            .is_none()
    );
    assert_eq!(runtime.activation_store().resident_bytes(), 0);
    assert_eq!(runtime.activation_store().reserved_bytes(), 0);
    assert_eq!(runtime.activation_store().quarantined_bytes(), 8);
    assert_eq!(runtime.activation_store().available_bytes(), 0);
    assert!(runtime.host_store().group(group).is_some());
    assert!(runtime.device_store().group(group).is_some());
    let events = require_ok(probe.timeline());
    assert_eq!(
        events
            .iter()
            .filter(|event| event.release_kind() == Some(ReleaseKind::DropFallback))
            .count(),
        1
    );
    assert_eq!(
        events
            .iter()
            .filter(|event| {
                event.operation() == ReferenceOperation::Memory(DeviceMemoryOperation::Synchronize)
            })
            .count() as u64,
        embedding_wait_call()
    );
    let quarantined = match diagnostics
        .iter()
        .find(|event| event.message == "withheld activation capacity after release failure")
    {
        Some(value) => value,
        None => panic!("activation quarantine diagnostic was not captured"),
    };
    assert_eq!(captured_field(quarantined, "activation_id"), "1");
    assert_eq!(captured_field(quarantined, "quarantined_bytes"), "8");
    assert_eq!(captured_field(quarantined, "release"), "uncertain");
    assert_eq!(captured_field(quarantined, "phase"), "cleanup");
    assert_eq!(captured_field(quarantined, "result"), "quarantined");
    let failure = match diagnostics
        .iter()
        .find(|event| event.message == "embedding execution synchronization failed")
    {
        Some(value) => value,
        None => panic!("embedding synchronization failure diagnostic was not captured"),
    };
    assert_eq!(captured_field(failure, "operation_index"), "0");
    assert_eq!(captured_field(failure, "token_id"), "1");
    assert_eq!(captured_field(failure, "activation_id"), "1");
    assert_eq!(captured_field(failure, "group_id"), "7");
    assert_eq!(captured_field(failure, "phase"), "synchronize");
    assert_eq!(captured_field(failure, "result"), "failed");
}

#[test]
fn repeat_execution_is_bounded_until_the_prior_activation_is_evicted() {
    let _guard = require_ok(TEST_LOCK.lock());
    let (_directory, mut runtime, _) = embedding_runtime(8);
    stage_embedding_weights(&mut runtime);
    let action = SchedulerAction::Execute {
        operation_index: 0,
        input: OperationInput::Token {
            execution: atlas_core::ExecutionContext::new(
                atlas_core::ExecutionTraceId::new(1),
                TokenId::new(2),
                atlas_core::TokenPosition::new(0),
            ),
        },
    };
    let first = match require_ok(runtime.execute_embedding_scheduler_action(action.clone())) {
        SchedulerActionOutcome::Executed { activation, .. } => activation,
        other => panic!("unexpected first outcome: {other:?}"),
    };
    assert!(matches!(
        runtime.execute_embedding_scheduler_action(action.clone()),
        Err(RuntimeError::InsufficientActivationCapacity { .. })
    ));
    require_ok(runtime.evict_activation(first));
    assert!(matches!(
        require_ok(runtime.execute_embedding_scheduler_action(action)),
        SchedulerActionOutcome::Executed { .. }
    ));
}

#[test]
fn activation_quarantine_explicit_eviction_release_failure_removes_without_reuse() {
    let _guard = require_ok(TEST_LOCK.lock());
    let faults = ReferenceFaultPlan::new().fail_release_on_call(1);
    let (_directory, mut runtime, group) = embedding_runtime_with_faults(8, faults);
    stage_embedding_weights(&mut runtime);
    let activation = match require_ok(runtime.execute_embedding_scheduler_action(
        SchedulerAction::Execute {
            operation_index: 0,
            input: OperationInput::Token {
                execution: atlas_core::ExecutionContext::new(
                    atlas_core::ExecutionTraceId::new(1),
                    TokenId::new(2),
                    atlas_core::TokenPosition::new(0),
                ),
            },
        },
    )) {
        SchedulerActionOutcome::Executed { activation, .. } => activation,
        other => panic!("unexpected execution outcome: {other:?}"),
    };
    let probe = runtime.device_memory().probe();

    let (result, diagnostics) = capture_diagnostics(|| runtime.evict_activation(activation));

    assert!(matches!(
        result,
        Err(RuntimeError::ActivationRelease {
            activation: failed,
            additional_failures: 0,
            source: BackendError::ReferenceMemoryFault {
                operation: DeviceMemoryOperation::Release,
                call: 1,
            },
        }) if failed == activation
    ));
    assert!(runtime.activation_store().activation(activation).is_none());
    assert_eq!(runtime.activation_store().resident_bytes(), 0);
    assert_eq!(runtime.activation_store().reserved_bytes(), 0);
    assert_eq!(runtime.activation_store().quarantined_bytes(), 8);
    assert_eq!(runtime.activation_store().available_bytes(), 0);
    assert!(runtime.host_store().group(group).is_some());
    assert!(runtime.device_store().group(group).is_some());
    assert_eq!(
        require_ok(probe.timeline())
            .iter()
            .filter(|event| event.release_kind() == Some(ReleaseKind::DropFallback))
            .count(),
        1
    );
    let quarantined = match diagnostics.iter().find(|event| {
        event.message == "withheld activation capacity after eviction release failure"
    }) {
        Some(value) => value,
        None => panic!("activation eviction quarantine diagnostic was not captured"),
    };
    assert_eq!(
        captured_field(quarantined, "activation_id"),
        activation.value().to_string()
    );
    assert_eq!(captured_field(quarantined, "quarantined_bytes"), "8");
    assert_eq!(captured_field(quarantined, "release"), "uncertain");
    assert_eq!(captured_field(quarantined, "phase"), "eviction");
    assert_eq!(captured_field(quarantined, "result"), "failed");
}

#[test]
fn runtime_drop_releases_activation_before_weight_allocation() {
    let _guard = require_ok(TEST_LOCK.lock());
    let (_directory, mut runtime, _) = embedding_runtime(8);
    stage_embedding_weights(&mut runtime);
    require_ok(
        runtime.execute_embedding_scheduler_action(SchedulerAction::Execute {
            operation_index: 0,
            input: OperationInput::Token {
                execution: atlas_core::ExecutionContext::new(
                    atlas_core::ExecutionTraceId::new(1),
                    TokenId::new(0),
                    atlas_core::TokenPosition::new(0),
                ),
            },
        }),
    );
    let probe = runtime.device_memory().probe();
    drop(runtime);

    let releases: Vec<u64> = require_ok(probe.timeline())
        .into_iter()
        .filter(|event| {
            event.operation() == ReferenceOperation::Memory(DeviceMemoryOperation::Release)
                && event.release_kind() == Some(ReleaseKind::Explicit)
        })
        .filter_map(|event| event.allocation().map(|serial| serial.value()))
        .collect();
    assert_eq!(releases, vec![2, 1]);
}

#[test]
fn runtime_drop_activation_release_failure_continues_to_weights_and_reports_uncertainty() {
    let _guard = require_ok(TEST_LOCK.lock());
    let faults = ReferenceFaultPlan::new().fail_release_on_call(1);
    let (_directory, mut runtime, _) = embedding_runtime_with_faults(8, faults);
    stage_embedding_weights(&mut runtime);
    require_ok(
        runtime.execute_embedding_scheduler_action(SchedulerAction::Execute {
            operation_index: 0,
            input: OperationInput::Token {
                execution: atlas_core::ExecutionContext::new(
                    atlas_core::ExecutionTraceId::new(1),
                    TokenId::new(0),
                    atlas_core::TokenPosition::new(0),
                ),
            },
        }),
    );
    let probe = runtime.device_memory().probe();

    let ((), events) = capture_diagnostics(|| drop(runtime));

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
        vec![(2, ReleaseKind::DropFallback), (1, ReleaseKind::Explicit)]
    );
    let diagnostic = match events
        .iter()
        .find(|event| event.message == "runtime shutdown could not confirm activation release")
    {
        Some(value) => value,
        None => panic!("shutdown activation diagnostic was not captured"),
    };
    assert_eq!(captured_field(diagnostic, "activation_id"), "1");
    assert_eq!(captured_field(diagnostic, "additional_failures"), "0");
    assert_eq!(captured_field(diagnostic, "unconfirmed_bytes"), "8");
    assert_eq!(captured_field(diagnostic, "release"), "uncertain");
    assert_eq!(captured_field(diagnostic, "phase"), "shutdown");
}

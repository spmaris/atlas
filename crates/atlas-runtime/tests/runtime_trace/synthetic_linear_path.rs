use crate::TEST_LOCK;
use atlas_backend_cpu::ReferenceDeviceMemory;
use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_core::{
    ActivationId, ExecutionContext, ExecutionTraceId, OperationKind, TokenId, TokenPosition,
};
use atlas_models::{
    ModelAdapter,
    synthetic::{SyntheticMoeAdapter, SyntheticMoeConfig},
};
use atlas_runtime::{
    ActivationStoreCapacity, DeviceStoreCapacity, HostStoreCapacity, OperationInput, Runtime,
    RuntimeDeviceCapacity, SchedulerActionOutcome,
};
type Event = std::collections::BTreeMap<String, String>;
#[derive(Default)]
struct Fields(Event);
impl tracing::field::Visit for Fields {
    fn record_debug(&mut self, f: &tracing::field::Field, v: &dyn std::fmt::Debug) {
        self.0.insert(f.name().into(), format!("{v:?}"));
    }
    fn record_str(&mut self, f: &tracing::field::Field, v: &str) {
        self.0.insert(f.name().into(), v.into());
    }
}
struct Capture(std::sync::Arc<std::sync::Mutex<Vec<Event>>>);
impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for Capture {
    fn on_event(&self, e: &tracing::Event<'_>, _: tracing_subscriber::layer::Context<'_, S>) {
        let mut f = Fields::default();
        e.record(&mut f);
        ok(self.0.lock()).push(f.0);
    }
}

use atlas_testkit::ok;

#[test]
fn synthetic_adapter_embedding_and_head_produce_literal_logits() {
    let _guard = ok(TEST_LOCK.lock());
    exercise_adapter(false, false);
}
#[test]
fn synthetic_adapter_executes_embedding_attention_prefix_then_isolated_head() {
    let _guard = ok(TEST_LOCK.lock());
    exercise_adapter(true, false);
}
#[test]
fn synthetic_adapter_routes_and_prepares_only_selected_experts() {
    let _guard = ok(TEST_LOCK.lock());
    exercise_adapter(true, true);
}
#[test]
fn synthetic_adapter_routes_and_executes_selected_experts() {
    let _guard = ok(TEST_LOCK.lock());
    use tracing_subscriber::layer::SubscriberExt;
    let sink = std::sync::Arc::new(std::sync::Mutex::new(vec![]));
    let subscriber = tracing_subscriber::registry().with(Capture(std::sync::Arc::clone(&sink)));
    tracing::subscriber::with_default(subscriber, exercise_expert_adapter);
    let events = ok(sink.lock());
    for position in [8, 9, 10] {
        let named = |message: &str| {
            events
                .iter()
                .filter(|e| {
                    e.get("message").map(String::as_str) == Some(message)
                        && e.get("token_position").map(String::as_str)
                            == Some(position.to_string().as_str())
                })
                .collect::<Vec<_>>()
        };
        let resolutions = named("selected weight resolution");
        let executions = named("expert execution finished");
        assert_eq!(resolutions.len(), 2);
        assert_eq!(executions.len(), 2);
        assert_eq!(named("selected expert operation finished").len(), 1);
        assert_eq!(named("token routing summary").len(), 1);
        for e in executions {
            assert_eq!(e.get("execution_trace_id"), Some(&"903".into()));
            assert_eq!(e.get("result"), Some(&"contribution_ready".into()));
            let resolution = resolutions
                .iter()
                .find(|r| r.get("group_id") == e.get("group_id"))
                .expect("correlated resolution");
            for key in [
                "selection_rank",
                "raw_router_score",
                "normalized_routing_weight",
                "layer",
                "operation_index",
            ] {
                assert_eq!(e.get(key), resolution.get(key));
            }
        }
    }
}
fn exercise_expert_adapter() {
    exercise_adapter_mode(true, true, true);
}
fn exercise_adapter(include_attention: bool, include_routing: bool) {
    exercise_adapter_mode(include_attention, include_routing, false);
}
fn exercise_adapter_mode(include_attention: bool, include_routing: bool, include_experts: bool) {
    let config = SyntheticMoeConfig::tiny();
    let mut tensors = vec![("token_embedding.weight".to_owned(), vec![16_u64, 8])];
    for layer in 0..2 {
        for projection in ["norm", "query", "key", "value", "output"] {
            tensors.push((
                format!("layers.{layer}.attention.{projection}.weight"),
                if projection == "norm" {
                    vec![8]
                } else {
                    vec![8, 8]
                },
            ));
        }
        tensors.push((format!("layers.{layer}.router.weight"), vec![8, 8]));
        for expert in 0..8 {
            for projection in ["gate", "up", "down"] {
                tensors.push((
                    format!("layers.{layer}.experts.{expert}.{projection}.weight"),
                    vec![8, 8],
                ));
            }
        }
    }
    tensors.push(("final_norm.weight".to_owned(), vec![8]));
    tensors.push(("lm_head.weight".to_owned(), vec![16, 8]));
    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    for (name, shape) in tensors {
        let elements = shape.iter().product::<u64>();
        let start = payload.len();
        for index in 0..elements {
            let value = if name == "token_embedding.weight" {
                (index % 8 + 1) as f32
            } else if name == "lm_head.weight" {
                (index / 8 + 1) as f32
            } else {
                0.
            };
            payload.extend(value.to_le_bytes());
        }
        header.insert(
            name,
            serde_json::json!({"dtype":"F32","shape":shape,"data_offsets":[start,payload.len()]}),
        );
    }
    let dir = ok(tempfile::tempdir());
    let path = dir.path().join("synthetic.safetensors");
    let header = ok(serde_json::to_vec(&header));
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header);
    bytes.extend(payload);
    ok(std::fs::write(&path, bytes));
    let checkpoint = ok(CheckpointIndex::open(CheckpointSource::SingleFile(path)));
    let plan = ok(SyntheticMoeAdapter.build_plan(&config, &checkpoint));
    let head = plan
        .operations()
        .iter()
        .position(|o| o.kind() == &OperationKind::LanguageModelHead)
        .expect("head");
    let mut runtime = ok(Runtime::new(
        plan,
        checkpoint,
        HostStoreCapacity::new(4096),
        ok(RuntimeDeviceCapacity::new(
            DeviceStoreCapacity::new(4096),
            ActivationStoreCapacity::new(if include_experts { 192 } else { 160 }),
        )),
        ReferenceDeviceMemory::with_reported_capacity(if include_experts { 4288 } else { 4256 }),
    ));
    let execution = ExecutionContext::new(
        ExecutionTraceId::new(903),
        TokenId::new(3),
        TokenPosition::new(8),
    );
    let mut input = None;
    for action in ok(runtime.next_actions(0, Some(OperationInput::Token { execution }), None)) {
        if let SchedulerActionOutcome::Executed { activation, .. } =
            ok(runtime.execute_embedding_scheduler_action(action))
        {
            input = Some(activation);
        }
    }
    let input = match input {
        Some(v) => v,
        None => panic!("embedding"),
    };
    let input = if include_attention {
        let mut prefix = None;
        for action in ok(runtime.next_actions(
            1,
            Some(OperationInput::Activation {
                execution: ExecutionContext::new(
                    execution.execution_trace_id(),
                    execution.token_id(),
                    TokenPosition::new(0),
                ),
                activation: input,
            }),
            None,
        )) {
            if let SchedulerActionOutcome::Executed { activation, .. } =
                ok(runtime.execute_attention_scheduler_action(action))
            {
                prefix = Some(activation);
            }
        }
        prefix.expect("attention prefix")
    } else {
        input
    };
    if include_routing {
        let mut token = atlas_runtime::TokenExecution::new(execution);
        let decision = if include_experts {
            let (decision, out) = ok(token.route_and_execute(&mut runtime, 2, 3, input));
            let id = match out {
                SchedulerActionOutcome::Executed { activation, .. } => activation,
                _ => panic!("expert output"),
            };
            let a = runtime
                .activation_store()
                .activation(id)
                .expect("expert output");
            assert_eq!(
                ok(runtime.device_memory().read_allocation_bytes(
                    a.allocations()[0].allocation(),
                    0,
                    a.byte_len()
                )),
                vec![0; 32]
            );
            ok(runtime.evict_activation(id));
            decision
        } else {
            ok(token.route_and_prepare(&mut runtime, 2, 3, input))
        };
        for entry in decision.selections() {
            assert_eq!(entry.raw_score(), 0.);
            assert_eq!(entry.normalized_weight(), Some(0.5));
        }
        let summary = token.finish();
        assert_eq!(summary.expert_execution_attempted, include_experts);
        assert_eq!(
            summary.executed_expert_count,
            if include_experts { 2 } else { 0 }
        );
        assert_eq!(
            (
                summary.selected_expert_count,
                summary.storage_hits,
                summary.checkpoint_bytes,
                summary.h2d_bytes
            ),
            (2, 2, 1792, 1792)
        );
        if include_experts {
            let first = decision.selected_groups().next().expect("selected");
            for (position, storage) in [(9, false), (10, true)] {
                ok(runtime.evict_device_group(first));
                if storage {
                    ok(runtime.evict_host_group(first));
                }
                let mut token = atlas_runtime::TokenExecution::new(ExecutionContext::new(
                    ExecutionTraceId::new(903),
                    TokenId::new(3),
                    TokenPosition::new(position),
                ));
                let (_, out) = ok(token.route_and_execute(&mut runtime, 2, 3, input));
                let id = match out {
                    SchedulerActionOutcome::Executed { activation, .. } => activation,
                    _ => panic!("expert output"),
                };
                ok(runtime.evict_activation(id));
                let s = token.finish();
                assert_eq!(
                    (
                        s.selected_expert_count,
                        s.executed_expert_count,
                        s.vram_hits,
                        s.ram_hits,
                        s.storage_hits,
                        s.checkpoint_bytes,
                        s.h2d_bytes
                    ),
                    (
                        2,
                        2,
                        1,
                        u64::from(!storage),
                        u64::from(storage),
                        if storage { 768 } else { 0 },
                        768
                    )
                );
            }
        }
    }
    let mut output = None;
    for action in ok(runtime.next_actions(
        head,
        Some(OperationInput::Activation {
            execution,
            activation: input,
        }),
        None,
    )) {
        if let SchedulerActionOutcome::Executed { activation, .. } =
            ok(runtime.execute_linear_scheduler_action(action))
        {
            output = Some(activation);
        }
    }
    let output: ActivationId = match output {
        Some(v) => v,
        None => panic!("logits"),
    };
    let a = runtime
        .activation_store()
        .activation(output)
        .expect("output");
    let actual = ok(runtime.device_memory().read_allocation_bytes(
        a.allocations()[a.span().allocation_index()].allocation(),
        a.span().offset(),
        a.span().length(),
    ));
    let expected: Vec<u8> = [
        36_f32, 72., 108., 144., 180., 216., 252., 288., 324., 360., 396., 432., 468., 504., 540.,
        576.,
    ]
    .into_iter()
    .flat_map(f32::to_le_bytes)
    .collect();
    assert_eq!(actual, expected);
    assert!(runtime.activation_store().activation(input).is_some());
}

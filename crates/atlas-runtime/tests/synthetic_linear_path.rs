use atlas_backends::ReferenceDeviceMemory;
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

fn ok<T, E: std::fmt::Debug>(r: Result<T, E>) -> T {
    match r {
        Ok(v) => v,
        Err(e) => panic!("{e:?}"),
    }
}

#[test]
fn synthetic_adapter_embedding_and_head_produce_literal_logits() {
    exercise_adapter(false, false);
}
#[test]
fn synthetic_adapter_executes_embedding_attention_prefix_then_isolated_head() {
    exercise_adapter(true, false);
}
#[test]
fn synthetic_adapter_routes_and_prepares_only_selected_experts() {
    exercise_adapter(true, true);
}
fn exercise_adapter(include_attention: bool, include_routing: bool) {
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
        tensors.push((format!("layers.{layer}.router.weight"), vec![2, 8]));
        for expert in 0..2 {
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
            ActivationStoreCapacity::new(160),
        )),
        ReferenceDeviceMemory::with_reported_capacity(4256),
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
                execution,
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
        let decision = ok(token.route_and_prepare(&mut runtime, 2, 3, input));
        for entry in decision.selections() {
            assert_eq!(entry.raw_score(), 0.);
            assert_eq!(entry.normalized_weight(), Some(0.5));
        }
        let summary = token.finish();
        assert_eq!(
            (
                summary.selected_expert_count,
                summary.storage_hits,
                summary.checkpoint_bytes,
                summary.h2d_bytes
            ),
            (2, 2, 1600, 1600)
        );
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

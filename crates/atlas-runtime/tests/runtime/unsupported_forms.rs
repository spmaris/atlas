use atlas_backend_cpu::ReferenceDeviceMemory;
use atlas_checkpoint::CheckpointIndex;
use atlas_core::{
    AttentionPlan, CarriedCollapsePlan, DynamicBlockFp8Ue8m0Policy, ExecutionContext,
    ExecutionTraceId, KvQuantizationSpan, ModelPlan, Operation, OperationKind, OutputRounding,
    PreMixTiming, QuantizedInputPolicy, TokenId, TokenPosition,
};
use atlas_models::{ModelAdapter, deepseek_v41::DeepSeekV41Adapter};
use atlas_runtime::{
    ActivationStoreCapacity, DeviceStoreCapacity, GenerationError, GenerationRequest,
    HostStoreCapacity, KvCacheStoreCapacity, OperationInput, Runtime, RuntimeDeviceCapacity,
    RuntimeError, generation_state_bytes,
};
use atlas_testkit::{
    deepseek_adapter_fixture as adapter_fixture, deepseek_v41_fixture::Layout, ok,
};

const SEED: u64 = 0x5eed_adab;
const TOKEN: TokenId = TokenId::new(3);

fn runtime(plan: ModelPlan, index: CheckpointIndex) -> Runtime<ReferenceDeviceMemory> {
    match open(plan, index) {
        Ok(value) => value,
        Err(error) => panic!("unexpected error: {error:?}"),
    }
}

fn open(
    plan: ModelPlan,
    index: CheckpointIndex,
) -> Result<Runtime<ReferenceDeviceMemory>, RuntimeError> {
    let capacity = ok(ok(RuntimeDeviceCapacity::new(
        DeviceStoreCapacity::new(1 << 26),
        ActivationStoreCapacity::new(1 << 20),
    ))
    .with_kv_caches(KvCacheStoreCapacity::new(1 << 20)));
    Runtime::new(
        plan,
        index,
        HostStoreCapacity::new(1 << 26),
        capacity,
        ReferenceDeviceMemory::with_reported_capacity(1 << 28),
    )
}

fn request() -> GenerationRequest {
    GenerationRequest::new(ExecutionTraceId::new(1), TOKEN, TokenPosition::new(0), 2)
}

fn context() -> ExecutionContext {
    ExecutionContext::new(ExecutionTraceId::new(1), TOKEN, TokenPosition::new(0))
}

/// `plan` with every operation passed through `edit`.
fn edited(plan: &ModelPlan, edit: impl Fn(&Operation) -> Operation) -> ModelPlan {
    ok(ModelPlan::new(
        "edited",
        plan.tensors().cloned().collect(),
        plan.weight_groups().cloned().collect(),
        plan.operations().iter().map(edit).collect(),
    ))
    .with_residual_streams(plan.residual_streams())
}

fn without_query_head_normalization(operation: &Operation) -> Operation {
    match (operation.kind(), operation.attention()) {
        (OperationKind::Attention { layer }, Some(AttentionPlan::LatentSink(latent))) => {
            let Some(group) = operation.required_weight_groups().next() else {
                panic!("attention without a weight group");
            };
            let plan = AttentionPlan::LatentSink(latent.without_query_head_normalization());
            Operation::with_attention(*layer, group, plan)
        }
        _ => operation.clone(),
    }
}

fn with_delayed_pre_mix(operation: &Operation) -> Operation {
    let streams = operation
        .hyper_connection()
        .map(|plan| plan.with_pre_mix_timing(PreMixTiming::PreviousSublayer));
    let group = operation.required_weight_groups().next();
    match (operation.kind(), streams, group) {
        (OperationKind::StreamMix { layer, site }, Some(streams), Some(group)) => {
            Operation::with_stream_mix(*layer, *site, group, streams)
        }
        (OperationKind::StreamCombine { layer, site }, Some(streams), _) => {
            Operation::with_stream_combine(*layer, *site, streams)
        }
        (OperationKind::StreamCollapse, _, _) => match operation.stream_collapse() {
            Some(collapse) => Operation::with_carried_stream_collapse(ok(
                CarriedCollapsePlan::new(collapse.streams(), collapse.hidden()),
            )),
            None => panic!("collapse without a plan"),
        },
        _ => operation.clone(),
    }
}

fn assert_refused(result: Result<(), RuntimeError>, index: usize, plan: &ModelPlan) {
    match result {
        Err(RuntimeError::UnsupportedOperation { operation, kind }) => {
            assert_eq!(operation, index);
            assert_eq!(
                Some(&kind),
                plan.operations().get(index).map(Operation::kind)
            );
        }
        other => panic!("operation {index}: expected UnsupportedOperation, got {other:?}"),
    }
}

/// Every way into `operations` refuses them before any weight is loaded.
fn assert_operations_refused(runtime: &mut Runtime<ReferenceDeviceMemory>, operations: &[usize]) {
    let first = operations[0];
    let generated = runtime.generate(request()).map(|_| ());
    assert_refused(generated, first, runtime.plan());
    let forward = runtime.execute_single_token_forward(context()).map(|_| ());
    assert_refused(forward, first, runtime.plan());
    for index in operations {
        let input = OperationInput::Token {
            execution: context(),
        };
        let actions = runtime.next_actions(*index, Some(input), None).map(|_| ());
        assert_refused(actions, *index, runtime.plan());
    }
    assert_eq!(runtime.host_store().resident_bytes(), 0);
    assert_eq!(runtime.device_store().resident_bytes(), 0);
}

fn indices(plan: &ModelPlan, changed: impl Fn(&Operation) -> bool) -> Vec<usize> {
    (0..plan.operations().len())
        .filter(|index| changed(&plan.operations()[*index]))
        .collect()
}

#[test]
fn a_plan_with_one_unexecutable_form_is_refused() {
    let tiny = adapter_fixture::adapter_tiny_window_only(SEED);
    let original = tiny.plan(&tiny.index());
    ok(runtime(edited(&original, Operation::clone), tiny.index()).generate(request()));

    let plain_queries = edited(&original, without_query_head_normalization);
    let attention = indices(&plain_queries, |operation| operation.attention().is_some());
    assert_operations_refused(&mut runtime(plain_queries, tiny.index()), &attention);

    let delayed = edited(&original, with_delayed_pre_mix);
    let streams = indices(&delayed, |operation| {
        operation.hyper_connection().is_some() || operation.carried_stream_collapse().is_some()
    });
    assert_operations_refused(&mut runtime(delayed, tiny.index()), &streams);
}

#[test]
fn a_shared_attention_plan_is_inspectable_but_never_run() {
    let layout = Layout::reduced();
    let checkpoint = layout.write(&[]);
    let index = ok(checkpoint.index());
    let plan = ok(DeepSeekV41Adapter.build_plan(&layout.parsed_config(), &index));
    assert!(matches!(
        generation_state_bytes(&plan, 16),
        Err(GenerationError::SharedCompressedRows { layer: 2 })
    ));
    // All but the operations whose form an executed model already has.
    let refused = indices(&plan, |operation| {
        !matches!(
            operation.kind(),
            OperationKind::Embedding
                | OperationKind::Routing { .. }
                | OperationKind::FinalNormalization
                | OperationKind::LanguageModelHead
        )
    });
    assert_eq!(refused.len(), 40 * 6 + 2 + 1);
    assert_operations_refused(&mut runtime(plan, index), &refused);
}

#[test]
fn a_prompt_with_an_excluded_token_is_refused() {
    let tiny = adapter_fixture::adapter_tiny_window_only(SEED);
    let index = tiny.index();
    let plan = tiny.plan(&index).with_excluded_tokens(vec![TOKEN]);
    match runtime(plan, index).generate(request()) {
        Err(RuntimeError::Generation(error)) => {
            assert!(matches!(
                *error,
                GenerationError::ExcludedToken { token: 3 }
            ));
        }
        other => panic!("expected ExcludedToken, got {other:?}"),
    }
}

#[test]
fn a_policy_with_an_unexecuted_part_is_refused() {
    let tiny = adapter_fixture::adapter_tiny_window_only(SEED);
    let executed = ok(DynamicBlockFp8Ue8m0Policy::new(
        128,
        64,
        OutputRounding::Bf16,
    ));
    let blocks_of_32 = ok(DynamicBlockFp8Ue8m0Policy::new(
        32,
        32,
        OutputRounding::Bf16,
    ));
    let with = |policy| {
        let index = tiny.index();
        let policy = QuantizedInputPolicy::DynamicBlockFp8Ue8m0(policy);
        let plan = tiny.plan(&index).with_quantized_input_policy(policy);
        open(plan, index).map(|_| ())
    };
    ok(with(executed));
    for policy in [
        blocks_of_32,
        executed.with_kv_span(KvQuantizationSpan::WholeRow),
        executed.with_quantized_output_down_input(),
    ] {
        assert!(matches!(
            with(policy),
            Err(RuntimeError::UnsupportedQuantizedInputPolicy { .. })
        ));
    }
}

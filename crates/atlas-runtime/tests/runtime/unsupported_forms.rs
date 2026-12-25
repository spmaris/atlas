use atlas_backend_cpu::ReferenceDeviceMemory;
use atlas_checkpoint::CheckpointIndex;
use atlas_core::{
    DynamicBlockFp8Ue8m0Policy, ExecutionTraceId, KvQuantizationSpan, ModelPlan, OutputRounding,
    QuantizedInputPolicy, TokenId, TokenPosition,
};
use atlas_runtime::{
    ActivationStoreCapacity, DeviceStoreCapacity, GenerationError, GenerationRequest,
    HostStoreCapacity, KvCacheStoreCapacity, Runtime, RuntimeDeviceCapacity, RuntimeError,
};
use atlas_testkit::{deepseek_adapter_fixture as adapter_fixture, ok};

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
fn a_policy_that_does_not_fit_the_weights_is_refused() {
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
    ok(with(executed.with_kv_span(KvQuantizationSpan::WholeRow)));
    // The checkpoint's weights are scaled in blocks of 128, and no FP8 product
    // takes activation groups of another width.
    for policy in [
        blocks_of_32,
        ok(DynamicBlockFp8Ue8m0Policy::new(
            64,
            64,
            OutputRounding::Bf16,
        )),
    ] {
        assert!(matches!(
            with(policy),
            Err(RuntimeError::UnsupportedQuantizedInputPolicy { .. })
        ));
    }
}

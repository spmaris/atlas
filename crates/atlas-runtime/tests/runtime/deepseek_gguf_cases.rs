//! The same tiny DeepSeek V4 model from safetensors and from GGUF, run by any
//! backend. A backend runs both, so results must match bit for bit.

use atlas_backend::{BackendError, ModelBackend};
use atlas_checkpoint::CheckpointIndex;
use atlas_core::{
    DynamicBlockFp8Ue8m0Policy, ExecutionContext, ExecutionTraceId, ModelPlan, OutputRounding,
    QuantizedInputPolicy, TokenId, TokenPosition,
};
use atlas_runtime::{
    ActivationStoreCapacity, DeviceStoreCapacity, GenerationRequest, HostStoreCapacity,
    KvCacheStoreCapacity, Runtime, RuntimeDeviceCapacity,
};
use atlas_testkit::{
    deepseek_adapter_fixture::{AdapterTiny, adapter_tiny, adapter_tiny_compressor_only},
    deepseek_gguf_fixture::DenseStorage,
    latent_fixture::{f32_values, ok},
};

const SEED: u64 = 0x5eed_adab;
const PROMPT: [u64; 6] = [3, 9, 1, 14, 6, 2];
const GENERATED: u64 = 36;

/// Reads bytes of a device allocation.
pub type Read<B> = fn(
    &B,
    &<B as atlas_backend::DeviceMemoryBackend>::Allocation,
    u64,
    u64,
) -> Result<Vec<u8>, BackendError>;

fn runtime<B: ModelBackend>(
    (index, plan): (CheckpointIndex, ModelPlan),
    qat: bool,
    memory: B,
) -> Runtime<B> {
    let plan = if qat {
        plan.with_quantized_input_policy(QuantizedInputPolicy::DynamicBlockFp8Ue8m0(ok(
            DynamicBlockFp8Ue8m0Policy::new(128, 64, OutputRounding::Bf16),
        )))
    } else {
        plan
    };
    ok(Runtime::new(
        plan,
        index,
        HostStoreCapacity::new(1 << 26),
        ok(ok(RuntimeDeviceCapacity::new(
            DeviceStoreCapacity::new(1 << 26),
            ActivationStoreCapacity::new(1 << 20),
        ))
        .with_kv_caches(KvCacheStoreCapacity::new(1 << 20))),
        memory,
    ))
}

fn safetensors(t: &AdapterTiny) -> (CheckpointIndex, ModelPlan) {
    let index = t.index();
    let plan = t.plan(&index);
    (index, plan)
}

/// All logits of one token.
fn logits<B: ModelBackend>(mut runtime: Runtime<B>, token: u64, read: Read<B>) -> Vec<u32> {
    let outcome = ok(runtime.execute_single_token_forward(ExecutionContext::new(
        ExecutionTraceId::new(7001),
        TokenId::new(token),
        TokenPosition::new(0),
    )));
    let Some(activation) = runtime.activation_store().activation(outcome.logits()) else {
        panic!("the logits activation is not resident");
    };
    let span = activation.span();
    let values = f32_values(&ok(read(
        runtime.device_memory(),
        activation.allocations()[span.allocation_index()].allocation(),
        span.offset(),
        span.length(),
    )));
    assert!(values.iter().any(|value| *value != 0.0));
    values.into_iter().map(f32::to_bits).collect()
}

/// Token and logit bits of every generated step; long enough to fill
/// compressors and run the indexer.
fn generated<B: ModelBackend>(mut runtime: Runtime<B>) -> Vec<(u64, u32)> {
    let output = ok(runtime.generate(GenerationRequest::from_prompt(
        ExecutionTraceId::new(7002),
        PROMPT.iter().copied().map(TokenId::new).collect(),
        GENERATED,
    )));
    output
        .steps()
        .iter()
        .map(|step| {
            (
                step.selected_token().value(),
                step.selected_logit().to_bits(),
            )
        })
        .collect()
}

/// BF16 holds every published value, so the results are those of safetensors.
pub fn lossless_gguf_equals_safetensors<B: ModelBackend>(memory: impl Fn() -> B, read: Read<B>) {
    for (t, parts) in [
        (adapter_tiny(SEED), 1),
        (adapter_tiny(SEED), 3),
        (adapter_tiny_compressor_only(SEED), 1),
    ] {
        let gguf = t.as_gguf(DenseStorage::Bf16, parts);
        for qat in [false, true] {
            for token in 0..t.args.vocab_size as u64 {
                assert_eq!(
                    logits(runtime(gguf.load(), qat, memory()), token, read),
                    logits(runtime(safetensors(&t), qat, memory()), token, read),
                    "parts={parts} qat={qat} token={token}"
                );
            }
            assert_eq!(
                generated(runtime(gguf.load(), qat, memory())),
                generated(runtime(safetensors(&t), qat, memory())),
                "parts={parts} qat={qat}"
            );
        }
    }
}

/// Q8_0 weights act exactly as the F32 values ggml's formula gives them, and
/// those are not the published values.
pub fn q8_0_gguf_equals_its_dequantized_values<B: ModelBackend>(
    memory: impl Fn() -> B,
    read: Read<B>,
) {
    let t = adapter_tiny(SEED);
    let blocks = t.as_gguf(DenseStorage::Q8_0, 1);
    let values = t.as_gguf(DenseStorage::F32OfQ8_0, 1);
    for qat in [false, true] {
        for token in 0..t.args.vocab_size as u64 {
            let quantized = logits(runtime(blocks.load(), qat, memory()), token, read);
            assert_eq!(
                quantized,
                logits(runtime(values.load(), qat, memory()), token, read),
                "qat={qat} token={token}"
            );
            assert_ne!(
                quantized,
                logits(runtime(safetensors(&t), qat, memory()), token, read)
            );
        }
        assert_eq!(
            generated(runtime(blocks.load(), qat, memory())),
            generated(runtime(values.load(), qat, memory())),
            "qat={qat}"
        );
    }
}

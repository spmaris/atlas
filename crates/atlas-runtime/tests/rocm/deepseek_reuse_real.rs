//! A real DeepSeek-V4-Flash conversation on ROCm with prompt reuse: each turn
//! equals the same prompt run on fresh caches, bit for bit, and prints both
//! times to first token. Ignored: needs ROCm and `ATLAS_DEEPSEEK_V4_ROOT`
//! (`models/DeepSeek-V4-Flash` by default). Run in release with --nocapture.

use std::path::PathBuf;

use atlas_backend_rocm::RocmDeviceMemory;
use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_core::{
    DynamicBlockFp8Ue8m0Policy, ExecutionTraceId, OutputRounding, QuantizedInputPolicy, TokenId,
};
use atlas_models::{
    ModelAdapter,
    deepseek_v4::{DeepSeekV4FlashAdapter, DeepSeekV4FlashConfig},
};
use atlas_runtime::{
    ActivationStoreCapacity, DeviceStoreCapacity, EmbeddingSource, GenerationOutcome,
    GenerationRequest, HostStoreCapacity, KvCacheStoreCapacity, Runtime, RuntimeDeviceCapacity,
    StageSynchronization, WeightEvictionPolicy,
};
use atlas_testkit::ok;

use super::qwen4_profile::{cli_sizing, device};

const ROWS: u64 = 4096;
const NEW_TOKENS: u64 = 4;
const SEED: [u64; 5] = [1042, 5531, 271, 8812, 344];

fn root() -> PathBuf {
    match std::env::var("ATLAS_DEEPSEEK_V4_ROOT") {
        Ok(path) => PathBuf::from(path),
        Err(_) => PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/DeepSeek-V4-Flash"),
    }
}

fn ids(count: usize, salt: u64) -> Vec<u64> {
    (0..count as u64)
        .map(|index| SEED[(index % 5) as usize] + (index / 5 + salt) * 97)
        .collect()
}

fn generate(runtime: &mut Runtime<RocmDeviceMemory>, prompt: &[u64]) -> GenerationOutcome {
    let request = GenerationRequest::from_prompt(
        ExecutionTraceId::new(0),
        prompt.iter().map(|id| TokenId::new(*id)).collect(),
        NEW_TOKENS,
    )
    .with_logits_digests(true);
    ok(runtime.generate(request))
}

fn ttft_ms(outcome: &GenerationOutcome) -> f64 {
    let first = outcome
        .steps()
        .first()
        .map_or(0, |step| step.latency_nanoseconds());
    (u128::from(outcome.prompt_nanoseconds()) + first) as f64 / 1.0e6
}

#[test]
#[ignore = "needs ROCm and the DeepSeek-V4-Flash checkpoint (ATLAS_DEEPSEEK_V4_ROOT); release, --nocapture"]
fn deepseek_rocm_conversation_with_reuse_equals_fresh_runs() {
    let root = root();
    let config: DeepSeekV4FlashConfig = ok(serde_json::from_slice(&ok(std::fs::read(
        root.join("config.json"),
    ))));
    let checkpoint = ok(CheckpointIndex::open(CheckpointSource::Manifest(
        root.join("model.safetensors.index.json"),
    )));
    let policy = ok(DynamicBlockFp8Ue8m0Policy::new(
        128,
        64,
        OutputRounding::Bf16,
    ));
    let plan = ok(DeepSeekV4FlashAdapter.build_plan(&config, &checkpoint))
        .with_quantized_input_policy(QuantizedInputPolicy::DynamicBlockFp8Ue8m0(policy));
    let device = device();
    let sizing = cli_sizing(&plan, &device);
    let capacity = ok(RuntimeDeviceCapacity::new(
        DeviceStoreCapacity::new(sizing.device_weights),
        ActivationStoreCapacity::new(sizing.activation),
    ));
    let capacity = ok(capacity.with_kv_caches(KvCacheStoreCapacity::new(sizing.kv)));
    let mut runtime = ok(Runtime::new(
        plan,
        checkpoint,
        HostStoreCapacity::new(sizing.host),
        capacity,
        ok(RocmDeviceMemory::open(device)),
    ))
    .with_weight_eviction(WeightEvictionPolicy::DecayedFrequency)
    .with_embedding_source(EmbeddingSource::CheckpointRow)
    .with_stage_synchronization(StageSynchronization::Deferred {
        experts: true,
        rest: true,
    });
    ok(runtime.preload_required_weights());
    let first = ids(40, 0);
    let warm = generate(&mut runtime, &first);
    let generated: Vec<u64> = warm.tokens().iter().map(|token| token.value()).collect();
    let second = [first.clone(), generated, ids(20, 7)].concat();
    // Diverges at 61, inside a ratio-4 group and the first ratio-128 group.
    let third = [second[..61].to_vec(), ids(15, 9)].concat();
    let fresh: Vec<GenerationOutcome> = [&first, &second, &third]
        .into_iter()
        .map(|prompt| generate(&mut runtime, prompt))
        .collect();
    ok(runtime.set_sequence_reuse(Some(ROWS)));
    let reused: Vec<GenerationOutcome> = [&first, &second, &third]
        .into_iter()
        .map(|prompt| generate(&mut runtime, prompt))
        .collect();
    let expected = [0, first.len() as u64 + NEW_TOKENS - 1, 61];
    let prompts = [&first, &second, &third];
    for (index, name) in ["first", "extend", "diverge"].into_iter().enumerate() {
        let (got, fresh) = (&reused[index], &fresh[index]);
        println!(
            "turn {name}: prompt {} reused {} ttft reuse {:.1} ms fresh {:.1} ms",
            prompts[index].len(),
            got.reused_prompt_tokens(),
            ttft_ms(got),
            ttft_ms(fresh)
        );
        assert_eq!(got.reused_prompt_tokens(), expected[index], "turn {name}");
        assert_eq!(got.tokens(), fresh.tokens(), "turn {name}: tokens");
        for (step, (a, b)) in got.steps().iter().zip(fresh.steps()).enumerate() {
            assert_eq!(
                a.logits_digest(),
                b.logits_digest(),
                "turn {name}: step {step}"
            );
            assert_eq!(
                a.selected_logit().to_bits(),
                b.selected_logit().to_bits(),
                "turn {name}: step {step}"
            );
        }
    }
}

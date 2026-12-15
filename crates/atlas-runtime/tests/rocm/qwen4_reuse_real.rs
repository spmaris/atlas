//! A real Qwen4 conversation on ROCm with sequence reuse: each turn equals the
//! same prompt run from a fresh state, bit for bit, and prints both times to
//! first token. Ignored: needs ROCm and `ATLAS_QWEN4_Q4_ROOT` (the pack by
//! default, or the BF16 checkpoint); `ATLAS_QWEN4_REUSE_SUM=parallel`
//! selects parallel summation. Run in release with --nocapture.

use std::path::PathBuf;

use atlas_backend_rocm::RocmDeviceMemory;
use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_core::{ExecutionTraceId, Summation, TokenId};
use atlas_models::{ModelAdapter, qwen4::Qwen4Adapter, qwen4::Qwen4Config};
use atlas_runtime::{
    ActivationStoreCapacity, DeviceStoreCapacity, EmbeddingSource, GenerationOutcome,
    GenerationRequest, HostStoreCapacity, KvCacheStoreCapacity, Runtime, RuntimeDeviceCapacity,
    StageSynchronization, WeightEvictionPolicy, sequence_reuse_bytes,
};
use atlas_testkit::ok;

use super::qwen4_profile::{cli_sizing, device};

const ROWS: u64 = 4096;
const NEW_TOKENS: u64 = 8;
const SEED: [u64; 5] = [760, 6511, 314, 9338, 369];

fn root() -> PathBuf {
    match std::env::var("ATLAS_QWEN4_Q4_ROOT") {
        Ok(path) => PathBuf::from(path),
        Err(_) => PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../models/Qwen4-35B-A3B-OBLITERATED-q4"),
    }
}

fn ids(count: usize, salt: u64) -> Vec<u64> {
    (0..count as u64)
        .map(|index| SEED[(index % 5) as usize] + (index / 5 + salt) * 101)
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
#[ignore = "needs ROCm and the Qwen4 checkpoint (ATLAS_QWEN4_Q4_ROOT); release, --nocapture"]
fn qwen4_rocm_conversation_with_reuse_equals_fresh_runs() {
    let summation = match std::env::var("ATLAS_QWEN4_REUSE_SUM").as_deref() {
        Ok("parallel") => Summation::Parallel,
        _ => Summation::Sequential,
    };
    let root = root();
    let config: Qwen4Config = ok(serde_json::from_slice(&ok(std::fs::read(
        root.join("config.json"),
    ))));
    let checkpoint = ok(CheckpointIndex::open(CheckpointSource::Manifest(
        root.join("model.safetensors.index.json"),
    )));
    let plan = ok(Qwen4Adapter.build_plan(&config, &checkpoint));
    let device = device();
    let sizing = cli_sizing(&plan, &device);
    let mark = ok(sequence_reuse_bytes(&plan));
    let capacity = ok(RuntimeDeviceCapacity::new(
        DeviceStoreCapacity::new(sizing.device_weights - mark),
        ActivationStoreCapacity::new(sizing.activation),
    ));
    let capacity = ok(capacity.with_kv_caches(KvCacheStoreCapacity::new(sizing.kv + mark)));
    let runtime = ok(Runtime::new(
        plan,
        checkpoint,
        HostStoreCapacity::new(sizing.host),
        capacity,
        ok(RocmDeviceMemory::open(device)),
    ));
    let mut runtime = ok(runtime.with_summation(summation))
        .with_weight_eviction(WeightEvictionPolicy::DecayedFrequency)
        .with_embedding_source(EmbeddingSource::CheckpointRow)
        .with_stage_synchronization(StageSynchronization::Deferred {
            experts: true,
            rest: true,
        });
    ok(runtime.preload_required_weights());
    let first = ids(120, 0);
    let warm = generate(&mut runtime, &first);
    let generated: Vec<u64> = warm.tokens().iter().map(|token| token.value()).collect();
    let second = [first.clone(), generated, ids(40, 7)].concat();
    let third = [second.clone(), ids(30, 9)].concat();
    // Fresh runs first so the reuse runs meet the same warm weights.
    let fresh: Vec<GenerationOutcome> = [&first, &second, &third]
        .into_iter()
        .map(|prompt| generate(&mut runtime, prompt))
        .collect();
    ok(runtime.set_sequence_reuse(Some(ROWS)));
    let reused: Vec<GenerationOutcome> = [&first, &second, &third]
        .into_iter()
        .map(|prompt| generate(&mut runtime, prompt))
        .collect();
    assert_eq!(
        reused[1].reused_prompt_tokens(),
        first.len() as u64 + NEW_TOKENS - 1
    );
    assert_eq!(reused[2].reused_prompt_tokens(), second.len() as u64);
    let prompts = [&first, &second, &third];
    for (index, name) in ["first", "live", "mark"].into_iter().enumerate() {
        let (got, fresh) = (&reused[index], &fresh[index]);
        println!(
            "turn {name}: prompt {} reused {} ttft reuse {:.1} ms fresh {:.1} ms",
            prompts[index].len(),
            got.reused_prompt_tokens(),
            ttft_ms(got),
            ttft_ms(fresh)
        );
        assert_eq!(got.tokens(), fresh.tokens(), "turn {name}: tokens");
        for (step, (a, b)) in got.steps().iter().zip(fresh.steps()).enumerate() {
            assert_eq!(
                a.logits_digest(),
                b.logits_digest(),
                "turn {name}: step {step}"
            );
        }
    }
}

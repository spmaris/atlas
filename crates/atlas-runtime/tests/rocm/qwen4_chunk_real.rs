//! A real Qwen4 prompt of 1,100 tokens on ROCm walked in chunks equals the same
//! prompt token by token, bit for bit, and prints prompt tokens per second for
//! each chunk size (`ATLAS_QWEN4_CHUNKS`, comma separated). Ignored: needs
//! ROCm and `ATLAS_QWEN4_Q4_ROOT` (the pack by default, or the BF16
//! checkpoint); `ATLAS_QWEN4_REUSE_SUM=parallel` selects parallel summation.
//! Run in release with --nocapture.

use std::path::PathBuf;

use atlas_backend::{FAST_LARGE_ROUTED_ROWS, LARGE_ROUTED_ROWS};
use atlas_backend_rocm::RocmDeviceMemory;
use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_core::{ExecutionTraceId, LinearArithmetic, Summation, TokenId};
use atlas_models::{ModelAdapter, qwen4::Qwen4Adapter, qwen4::Qwen4Config};
use atlas_runtime::{
    ActivationStoreCapacity, DeviceStoreCapacity, EmbeddingSource, GenerationOutcome,
    GenerationRequest, HostStoreCapacity, KvCacheStoreCapacity, LARGE_PROMPT_CHUNK_ROWS,
    PROMPT_CHUNK_ROWS, Runtime, RuntimeDeviceCapacity, StageSynchronization, WeightEvictionPolicy,
    qwen4_streams_bytes_with,
};
use atlas_testkit::ok;

use super::qwen4_profile::{CLI_CONTEXT_ROWS, cli_sizing, device};
use super::qwen4_reuse::cases::check_chunk_scratch;

const PROMPT: usize = 1100;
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

fn chunks() -> Vec<u64> {
    std::env::var("ATLAS_QWEN4_CHUNKS")
        .ok()
        .map(|list| {
            list.split(',')
                .filter_map(|n| n.trim().parse().ok())
                .collect()
        })
        .unwrap_or_else(|| vec![2, 8, 16, 32, 64, 256, 512])
}

#[test]
#[ignore = "needs ROCm and the Qwen4 checkpoint (ATLAS_QWEN4_Q4_ROOT); release, --nocapture"]
fn qwen4_rocm_chunked_prompt_equals_token_by_token() {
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
    let mut sizing = cli_sizing(&plan, &device);
    // The state of the largest chunk, taken from the weights as the CLI does.
    let state = |chunk| ok(qwen4_streams_bytes_with(&plan, 1, CLI_CONTEXT_ROWS, chunk));
    let more = state(LARGE_PROMPT_CHUNK_ROWS) - state(PROMPT_CHUNK_ROWS);
    sizing.kv += more;
    sizing.device_weights -= more;
    let capacity = ok(RuntimeDeviceCapacity::new(
        DeviceStoreCapacity::new(sizing.device_weights),
        ActivationStoreCapacity::new(sizing.activation),
    ));
    let capacity = ok(capacity.with_kv_caches(KvCacheStoreCapacity::new(sizing.kv)));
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
        })
        .with_prompt_chunk(1);
    ok(runtime.preload_required_weights());
    let prompt = ids(PROMPT, 3);
    generate(&mut runtime, &prompt);
    let single = generate(&mut runtime, &prompt);
    let rate = |outcome: &GenerationOutcome| {
        (PROMPT - 1) as f64 / (outcome.prompt_nanoseconds() as f64 / 1.0e9)
    };
    println!("chunk 1: prompt {:.1} tok/s", rate(&single));
    // Twice: as required weights only, then with every routed expert resident,
    // where the device selects experts and large chunks run them grouped.
    let counter = ok(RocmDeviceMemory::open(self::device()));
    for resident in [false, true] {
        if resident {
            ok(runtime.preload_routed_weights());
        }
        for chunk in chunks() {
            ok(runtime.set_prompt_chunk(chunk));
            let before = counter.large_experts_engaged();
            let got = generate(&mut runtime, &prompt);
            let large = counter.large_experts_engaged() - before;
            println!(
                "chunk {chunk} resident {resident}: prompt {:.1} tok/s, large {large}",
                rate(&got)
            );
            let expected = resident && chunk >= LARGE_ROUTED_ROWS as u64;
            assert_eq!(large > 0, expected, "chunk {chunk}: large expert kernels");
            assert_eq!(got.tokens(), single.tokens(), "chunk {chunk}: tokens");
            for (step, (a, b)) in got.steps().iter().zip(single.steps()).enumerate() {
                assert_eq!(
                    a.logits_digest(),
                    b.logits_digest(),
                    "chunk {chunk}: step {step}"
                );
            }
        }
    }
    // Fast arithmetic groups from 17 rows, by the chunk alone: 64 chunks of 17
    // and a rest of 11, then two of 512 and a rest of 75, then one of 1024 and
    // that rest. Decode adds nothing.
    runtime.set_linear_arithmetic(LinearArithmetic::Fast);
    let mut launches = |chunk| {
        ok(runtime.set_prompt_chunk(chunk));
        let before = counter.fast_experts_engaged();
        let got = generate(&mut runtime, &prompt);
        let digests: Vec<_> = got.steps().iter().map(|s| s.logits_digest()).collect();
        let calls = counter.fast_experts_engaged() - before;
        (calls, got.tokens().to_vec(), digests)
    };
    let chunks = [
        FAST_LARGE_ROUTED_ROWS as u64 - 1,
        17,
        PROMPT_CHUNK_ROWS,
        LARGE_PROMPT_CHUNK_ROWS,
    ];
    let [below, least, most, larger] = chunks.map(&mut launches);
    // Both sizes leave the same rest, so every row ran the same kernels.
    assert!(larger.1 == most.1, "tokens at 512 and 1024 rows");
    assert!(larger.2 == most.2, "logits at 512 and 1024 rows");
    let [below, least, most, larger] = [below.0, least.0, most.0, larger.0];
    println!(
        "fast expert calls: {below} at 16 rows, {least} at 17, {most} at 512, {larger} at 1024"
    );
    assert_eq!(larger * 3, most * 2, "calls at 1024 rows");
    assert_eq!(below, 0, "fast kernels below their limit");
    assert!(most > 0, "the fast kernels did not run");
    assert_eq!(least * 3, most * 64, "calls of the fast kernels");
    runtime.set_linear_arithmetic(LinearArithmetic::Precise);
    ok(runtime.set_prompt_chunk(PROMPT_CHUNK_ROWS));
    check_chunk_scratch(&mut runtime, &prompt, 512);
}

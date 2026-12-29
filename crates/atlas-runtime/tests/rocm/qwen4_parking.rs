//! Parked Qwen4 conversations on ROCm: the tiny model in both arithmetics, and the
//! released pack. Ignored: they need the device; the real one also
//! `ATLAS_QWEN4_Q4_ROOT`, in release with --nocapture.

mod scratch_refusal;

use std::path::PathBuf;

use atlas_backend_rocm::RocmDeviceMemory;
use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_core::{LinearArithmetic, Summation};
use atlas_models::{ModelAdapter, qwen4::Qwen4Adapter, qwen4::Qwen4Config};
use atlas_runtime::{
    ActivationStoreCapacity, DeviceStoreCapacity, EmbeddingSource, GenerationOutcome,
    HostStoreCapacity, KvCacheStoreCapacity, Runtime, RuntimeDeviceCapacity, StageSynchronization,
    WeightEvictionPolicy, qwen4_streams_bytes_with, sequence_reuse_bytes,
};
use atlas_testkit::ok;

use super::qwen4_profile::{cli_sizing, device};
use super::qwen4_reuse::{checkpoint, runtime};
#[path = "../runtime/qwen4_parking_cases.rs"]
pub(super) mod cases;
use cases::{FIRST_LENGTHS, assert_same, check_turns, request, standard_orders};

#[test]
#[ignore = "needs ROCm"]
fn rocm_conversations_taking_turns_equal_each_one_alone() {
    for packed in [false, true] {
        let directory = checkpoint(packed);
        for arithmetic in [LinearArithmetic::Precise, LinearArithmetic::Fast] {
            let make = || {
                runtime(directory.path(), Summation::Sequential).with_linear_arithmetic(arithmetic)
            };
            for order in standard_orders() {
                for first in FIRST_LENGTHS {
                    check_turns(&make, &first, &order, 15);
                }
            }
        }
    }
}

/// The released 4-bit pack as `serve` runs it, for `rows` tokens of context.
pub(super) fn real_runtime(
    rows: u64,
    chunk: u64,
    arithmetic: LinearArithmetic,
) -> Runtime<RocmDeviceMemory> {
    let root = match std::env::var("ATLAS_QWEN4_Q4_ROOT") {
        Ok(path) => PathBuf::from(path),
        Err(error) => panic!("ATLAS_QWEN4_Q4_ROOT: {error}"),
    };
    let config: Qwen4Config = ok(serde_json::from_slice(&ok(std::fs::read(
        root.join("config.json"),
    ))));
    let index = CheckpointSource::Manifest(root.join("model.safetensors.index.json"));
    let checkpoint = ok(CheckpointIndex::open(index));
    let plan = ok(Qwen4Adapter.build_plan(&config, &checkpoint));
    let device = device();
    let sizing = cli_sizing(&plan, &device);
    let kv = ok(qwen4_streams_bytes_with(&plan, 1, rows, chunk)) + ok(sequence_reuse_bytes(&plan));
    let weights = sizing.device_weights + sizing.kv - kv;
    let capacity = ok(RuntimeDeviceCapacity::new(
        DeviceStoreCapacity::new(weights),
        ActivationStoreCapacity::new(sizing.activation),
    ));
    let runtime = ok(Runtime::new(
        plan,
        checkpoint,
        HostStoreCapacity::new(sizing.host / 2),
        ok(capacity.with_kv_caches(KvCacheStoreCapacity::new(kv))),
        ok(RocmDeviceMemory::open(device)),
    ));
    let summation = match arithmetic {
        LinearArithmetic::Fast => Summation::Parallel,
        LinearArithmetic::Precise => Summation::Sequential,
    };
    let mut runtime = ok(runtime.with_summation(summation))
        .with_linear_arithmetic(arithmetic)
        .with_prompt_chunk(chunk)
        .with_sequence_reuse(rows)
        .with_weight_eviction(WeightEvictionPolicy::DecayedFrequency)
        .with_embedding_source(EmbeddingSource::CheckpointRow)
        .with_stage_synchronization(StageSynchronization::Deferred {
            experts: true,
            rest: true,
        });
    ok(runtime.preload_required_weights());
    ok(runtime.preload_routed_weights());
    runtime
}

pub(super) fn ids(count: usize, salt: u64) -> Vec<u64> {
    const SEED: [u64; 5] = [760, 6511, 314, 9338, 369];
    (0..count as u64)
        .map(|at| SEED[(at % 5) as usize] + (at / 5 % 400 + salt) * 101)
        .collect()
}

/// Three conversations around and past the 2,048 tokens of the indexer's budget.
/// Each one alone first, then all in turn on the same runtime with parking.
#[test]
#[ignore = "needs ROCm and ATLAS_QWEN4_Q4_ROOT; release, --nocapture"]
fn rocm_real_conversations_taking_turns_equal_each_one_alone() {
    const TOKENS: u64 = 16;
    for arithmetic in [LinearArithmetic::Fast, LinearArithmetic::Precise] {
        let mut runtime = real_runtime(8192, 512, arithmetic);
        let mut prompts: Vec<Vec<Vec<u64>>> = Vec::new();
        let mut alone: Vec<Vec<GenerationOutcome>> = Vec::new();
        for (salt, length) in [(0, 6001), (3, 2040), (7, 300)] {
            ok(runtime.drop_retained_sequence());
            let mut prompt = ids(length, salt);
            let (mut asked, mut answered) = (Vec::new(), Vec::new());
            for turn in 0..3_u64 {
                let outcome = ok(runtime.generate(request(&prompt, TOKENS)));
                asked.push(prompt.clone());
                // The second turn goes on at the end, the third at the mark.
                let kept = if turn == 0 { TOKENS as usize } else { 0 };
                let reply = outcome.tokens().iter().take(kept);
                prompt.extend(reply.map(|token| token.value()));
                prompt.extend(ids(37, salt + turn + 11));
                answered.push(outcome);
            }
            prompts.push(asked);
            alone.push(answered);
        }
        ok(runtime.drop_retained_sequence());
        let mut runtime = runtime.with_conversation_parking(Some(4 << 30));
        for (who, turn) in [
            (0, 0),
            (1, 0),
            (0, 1),
            (2, 0),
            (1, 1),
            (0, 2),
            (2, 1),
            (1, 2),
            (2, 2),
        ] {
            let got = ok(runtime.generate(request(&prompts[who][turn], TOKENS)));
            let want = &alone[who][turn];
            assert_same(&got, want);
            assert_eq!(got.reused_prompt_tokens(), want.reused_prompt_tokens());
            ok(runtime.poison_spare_rows());
            println!(
                "{arithmetic:?} conversation {who} turn {turn}: {} prompt tokens, {} reused, equal",
                got.prompt_tokens(),
                got.reused_prompt_tokens()
            );
        }
    }
}

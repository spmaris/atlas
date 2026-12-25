//! Four real Qwen4 sequences decoded together on ROCm equal each decoded
//! alone, logits bit for bit. Ignored: needs ROCm and the checkpoints
//! (`ATLAS_QWEN4_Q4_ROOT` for the pack, `ATLAS_QWEN4_STOCK_ROOT` for the pack with
//! int8 shared experts, `ATLAS_QWEN4_ROOT` for BF16). Run in release.

use std::{path::PathBuf, sync::Mutex};

use atlas_backend_rocm::RocmDeviceMemory;
use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_core::{LinearArithmetic, Summation};
use atlas_models::{ModelAdapter, qwen4::Qwen4Adapter, qwen4::Qwen4Config};
use atlas_runtime::{
    ActivationStoreCapacity, DeviceStoreCapacity, EmbeddingSource, HostStoreCapacity,
    KvCacheStoreCapacity, Runtime, RuntimeDeviceCapacity, StageSynchronization,
    WeightEvictionPolicy,
};
use atlas_testkit::ok;

use super::qwen4_profile::{cli_sizing, device};
use super::qwen4_streams::cases::{check_streams, check_wants};

/// One model on the device at a time: the real-model tests run one after another.
pub(super) static DEVICE: Mutex<()> = Mutex::new(());

pub(super) fn root(variable: &str, default: &str) -> PathBuf {
    match std::env::var(variable) {
        Ok(path) => PathBuf::from(path),
        Err(_) => PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../models")
            .join(default),
    }
}

pub(super) fn runtime(root: &std::path::Path, summation: Summation) -> Runtime<RocmDeviceMemory> {
    let config: Qwen4Config = ok(serde_json::from_slice(&ok(std::fs::read(
        root.join("config.json"),
    ))));
    let checkpoint = ok(CheckpointIndex::open(CheckpointSource::Manifest(
        root.join("model.safetensors.index.json"),
    )));
    let plan = ok(Qwen4Adapter.build_plan(&config, &checkpoint));
    let device = device();
    let sizing = cli_sizing(&plan, &device);
    // The single-sequence sizing holds one state; the other three come from the weights,
    // which must still leave room for every packed expert.
    let streams = 512 << 20;
    let capacity = ok(RuntimeDeviceCapacity::new(
        DeviceStoreCapacity::new(sizing.device_weights - streams),
        ActivationStoreCapacity::new(sizing.activation),
    ));
    let capacity = ok(capacity.with_kv_caches(KvCacheStoreCapacity::new(sizing.kv + streams)));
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
    // As the CLI does: only with resident experts do several rows share an expert launch.
    if runtime.plan().holds_packed_experts() {
        ok(runtime.preload_routed_weights());
    }
    runtime
}

/// Prompts of different lengths, one past the indexer budget; one stops early.
fn check(root: &std::path::Path, summation: Summation) {
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut rt = runtime(root, summation);
    check_streams(&mut rt, &[3, 41, 17, 9], &[6, 6, 2, 6]);
}

#[test]
#[ignore = "needs ROCm and the Qwen4 pack (ATLAS_QWEN4_Q4_ROOT); release"]
fn qwen4_rocm_real_pack_streams_equal_each_alone() {
    check(
        &root("ATLAS_QWEN4_Q4_ROOT", "Qwen4-35B-A3B-OBLITERATED-q4"),
        Summation::Sequential,
    );
}

#[test]
#[ignore = "needs ROCm and the Qwen4 pack (ATLAS_QWEN4_Q4_ROOT); release"]
fn qwen4_rocm_real_pack_parallel_streams_equal_each_alone() {
    check(
        &root("ATLAS_QWEN4_Q4_ROOT", "Qwen4-35B-A3B-OBLITERATED-q4"),
        Summation::Parallel,
    );
}

#[test]
#[ignore = "needs ROCm and the Qwen4 BF16 checkpoint (ATLAS_QWEN4_ROOT); release"]
fn qwen4_rocm_real_bf16_streams_equal_each_alone() {
    check(
        &root("ATLAS_QWEN4_ROOT", "Qwen4-35B-A3B-OBLITERATED"),
        Summation::Sequential,
    );
}

/// Only int8 shared experts join the routed experts of a step's streams in one
/// overlap. The prompts leave 40 and 16 rows to read, more than that path
/// takes, so with two streams every merged call belongs to a decode step.
#[test]
#[ignore = "needs ROCm and the q4d8 pack (ATLAS_QWEN4_STOCK_ROOT); release"]
fn qwen4_rocm_real_int8_pack_streams_run_merged_experts() {
    const STEPS: usize = 22;
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let pack = root("ATLAS_QWEN4_STOCK_ROOT", "Qwen4-35B-A3B-q4d8");
    let mut rt = runtime(&pack, Summation::Parallel);
    for arithmetic in [LinearArithmetic::Precise, LinearArithmetic::Fast] {
        rt.set_linear_arithmetic(arithmetic);
        check_wants(&mut rt, &[3, 41, 17, 9, 5, 12, 2], 6);
        for (lengths, steps) in [
            (&[41, 17][..], &[STEPS, STEPS][..]),
            (&[3, 41, 17, 9], &[6, 6, 2, 6]),
        ] {
            let before = rt.device_memory().routed_moe_rows_engaged();
            check_streams(&mut rt, lengths, steps);
            let merged = rt.device_memory().routed_moe_rows_engaged() - before;
            let streams = lengths.len();
            println!("{streams} streams, {arithmetic:?}: {merged} merged expert calls");
            if streams == 2 {
                assert!(
                    merged >= STEPS as u64,
                    "{merged} merged calls in {STEPS} steps"
                );
            }
        }
    }
}

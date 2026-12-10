//! Qwen4 on ROCm past the indexer budget: logits digests equal the oracle dump (ignored).

use std::path::PathBuf;
use std::time::Instant;

use atlas_backend_rocm::RocmDeviceMemory;
use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_core::{Summation, TokenId, TokenPosition};
use atlas_models::{ModelAdapter, qwen4::Qwen4Adapter, qwen4::Qwen4Config};
use atlas_runtime::{
    ActivationStoreCapacity, DeviceStoreCapacity, EmbeddingSource, HostStoreCapacity,
    KvCacheStoreCapacity, Runtime, RuntimeDeviceCapacity, StageSynchronization,
    WeightEvictionPolicy, generation_state_bytes, logits_digest,
};
use atlas_testkit::ok;

use super::qwen4_profile::{cli_sizing, device};

fn env_path(name: &str) -> PathBuf {
    match std::env::var(name) {
        Ok(path) => PathBuf::from(path),
        Err(_) => panic!("{name} is not set"),
    }
}

fn argmax(logits: &[f32]) -> usize {
    let mut best = 0;
    for (index, value) in logits.iter().enumerate() {
        if *value > logits[best] {
            best = index;
        }
    }
    best
}

#[test]
#[ignore = "needs ROCm, ATLAS_QWEN4_ROOT, ATLAS_QWEN4_LONG_IDS and ATLAS_QWEN4_LONG_DUMP; release"]
fn qwen4_rocm_long_prompt_equals_the_oracle_dump() {
    let root = env_path("ATLAS_QWEN4_ROOT");
    let ids: Vec<u32> = ok(serde_json::from_slice(&ok(std::fs::read(env_path(
        "ATLAS_QWEN4_LONG_IDS",
    )))));
    let dump = ok(std::fs::read_to_string(env_path("ATLAS_QWEN4_LONG_DUMP")));
    let expected: Vec<&str> = dump.lines().collect();
    assert_eq!(expected.len(), ids.len(), "the dump is incomplete");
    let summation = match std::env::var("ATLAS_QWEN4_LONG_SUM").as_deref() {
        Ok("parallel") => Summation::Parallel,
        _ => Summation::Sequential,
    };
    let config: Qwen4Config = ok(serde_json::from_slice(&ok(std::fs::read(
        root.join("config.json"),
    ))));
    let checkpoint = ok(CheckpointIndex::open(CheckpointSource::Manifest(
        root.join("model.safetensors.index.json"),
    )));
    let plan = ok(Qwen4Adapter.build_plan(&config, &checkpoint));
    let device = device();
    let sizing = cli_sizing(&plan, &device);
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
        });
    ok(runtime.preload_required_weights());
    let mut state = ok(runtime.new_qwen4_state(ids.len() as u64));
    let indexer = config.indexer();
    let (ratio, groups) = (u64::from(indexer.ratio), u64::from(indexer.group_budget()));
    let (mut below, mut past) = ((0.0_f64, 0_u32), (0.0_f64, 0_u32));
    for (position, token) in ids.iter().enumerate() {
        let started = Instant::now();
        let logits = ok(runtime.run_qwen4_token(
            TokenId::new(u64::from(*token)),
            TokenPosition::new(position as u64),
            &mut state,
        ));
        let seconds = started.elapsed().as_secs_f64();
        let slot = match (position as u64 + 1) / ratio > groups {
            true => &mut past,
            false => &mut below,
        };
        if position >= 16 {
            slot.0 += seconds;
            slot.1 += 1;
        }
        let line = format!(
            "{position} {:016x} {}",
            logits_digest(&logits),
            argmax(&logits)
        );
        assert_eq!(line, expected[position], "row {position} differs");
    }
    ok(runtime.release_qwen4_state(state));
    println!(
        "rows {}: below the limit {:.2} ms/row, limited {:.2} ms/row over {} rows",
        ids.len(),
        below.0 * 1e3 / f64::from(below.1.max(1)),
        past.0 * 1e3 / f64::from(past.1.max(1)),
        past.1
    );
}

#[test]
#[ignore = "needs ROCm, ATLAS_QWEN4_ROOT, ATLAS_QWEN4_LONG_IDS and ATLAS_QWEN4_SPEED_ROWS; release"]
fn qwen4_rocm_long_decode_speed() {
    let root = env_path("ATLAS_QWEN4_ROOT");
    let ids: Vec<u32> = ok(serde_json::from_slice(&ok(std::fs::read(env_path(
        "ATLAS_QWEN4_LONG_IDS",
    )))));
    let rows: u64 = match std::env::var("ATLAS_QWEN4_SPEED_ROWS") {
        Ok(value) => ok(value.parse()),
        Err(_) => panic!("ATLAS_QWEN4_SPEED_ROWS is not set"),
    };
    let summation = match std::env::var("ATLAS_QWEN4_LONG_SUM").as_deref() {
        Ok("parallel") => Summation::Parallel,
        _ => Summation::Sequential,
    };
    let config: Qwen4Config = ok(serde_json::from_slice(&ok(std::fs::read(
        root.join("config.json"),
    ))));
    let checkpoint = ok(CheckpointIndex::open(CheckpointSource::Manifest(
        root.join("model.safetensors.index.json"),
    )));
    let plan = ok(Qwen4Adapter.build_plan(&config, &checkpoint));
    let device = device();
    let sizing = cli_sizing(&plan, &device);
    let kv = ok(generation_state_bytes(&plan, rows));
    let weights = (sizing.device_weights + sizing.kv)
        .checked_sub(kv)
        .expect("the state does not fit the card");
    let capacity = ok(RuntimeDeviceCapacity::new(
        DeviceStoreCapacity::new(weights),
        ActivationStoreCapacity::new(sizing.activation),
    ));
    let capacity = ok(capacity.with_kv_caches(KvCacheStoreCapacity::new(kv)));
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
    if runtime.plan().holds_packed_experts() {
        ok(runtime.preload_routed_weights());
    }
    let mut state = ok(runtime.new_qwen4_state(rows));
    let eighth = (rows / 8).max(1);
    let mut window = 0.0_f64;
    let mut tail = 0.0_f64;
    for position in 0..rows {
        let token = ids[position as usize % ids.len()];
        let started = Instant::now();
        let _ = ok(runtime.run_qwen4_token(
            TokenId::new(u64::from(token)),
            TokenPosition::new(position),
            &mut state,
        ));
        let seconds = started.elapsed().as_secs_f64();
        window += seconds;
        if position + 64 >= rows {
            tail += seconds;
        }
        if (position + 1) % eighth == 0 {
            println!(
                "rows {}..{}: {:.2} ms/row",
                position + 1 - eighth,
                position + 1,
                window * 1e3 / eighth as f64
            );
            window = 0.0;
        }
    }
    println!(
        "rows {rows}: last 64 rows {:.2} ms/row, state {kv} bytes",
        tail * 1e3 / 64.0
    );
    ok(runtime.release_qwen4_state(state));
}

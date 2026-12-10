//! Dumps oracle logits digests on a long real prompt for `tests/rocm/qwen4_long.rs` (ignored).

use std::io::Write;
use std::path::PathBuf;

use atlas_oracle::qwen4::{Precision, Qwen4Model, Summation};
use atlas_runtime::logits_digest;
use atlas_testkit::ok;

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
#[ignore = "needs ATLAS_QWEN4_ROOT, ATLAS_QWEN4_LONG_IDS and ATLAS_QWEN4_LONG_DUMP; run in release"]
fn qwen4_oracle_long_prompt_dump() {
    let root = env_path("ATLAS_QWEN4_ROOT");
    let ids: Vec<u32> = ok(serde_json::from_slice(&ok(std::fs::read(env_path(
        "ATLAS_QWEN4_LONG_IDS",
    )))));
    let order = match std::env::var("ATLAS_QWEN4_LONG_SUM").as_deref() {
        Ok("parallel") => Summation::Parallel,
        _ => Summation::Sequential,
    };
    let model = ok(Qwen4Model::open_with(&root, Precision::Bf16, order));
    let mut state = model.new_state();
    let mut out = ok(std::fs::File::create(env_path("ATLAS_QWEN4_LONG_DUMP")));
    for (position, token) in ids.iter().enumerate() {
        let logits = ok(model.step(&mut state, *token, false)).logits;
        let line = format!(
            "{position} {:016x} {}\n",
            logits_digest(&logits),
            argmax(&logits)
        );
        ok(out.write_all(line.as_bytes()));
        ok(out.flush());
    }
}

#[test]
#[ignore = "needs ATLAS_QWEN4_ROOT, ATLAS_QWEN4_LONG_IDS and ATLAS_QWEN4_LONG_DUMP; run in release"]
fn qwen4_cpu_long_prompt_equals_the_oracle_dump() {
    use atlas_backend_cpu::ReferenceDeviceMemory;
    use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
    use atlas_core::{Summation as Order, TokenId, TokenPosition};
    use atlas_models::{ModelAdapter, qwen4::Qwen4Adapter, qwen4::Qwen4Config};
    use atlas_runtime::{
        ActivationStoreCapacity, DeviceStoreCapacity, HostStoreCapacity, Runtime,
        RuntimeDeviceCapacity, WeightEvictionPolicy,
    };
    let root = env_path("ATLAS_QWEN4_ROOT");
    let ids: Vec<u32> = ok(serde_json::from_slice(&ok(std::fs::read(env_path(
        "ATLAS_QWEN4_LONG_IDS",
    )))));
    let dump = ok(std::fs::read_to_string(env_path("ATLAS_QWEN4_LONG_DUMP")));
    let expected: Vec<&str> = dump.lines().collect();
    let rows = match std::env::var("ATLAS_QWEN4_LONG_ROWS") {
        Ok(value) => ok(value.parse::<usize>()),
        Err(_) => ids.len(),
    };
    let order = match std::env::var("ATLAS_QWEN4_LONG_SUM").as_deref() {
        Ok("parallel") => Order::Parallel,
        _ => Order::Sequential,
    };
    let config: Qwen4Config = ok(serde_json::from_slice(&ok(std::fs::read(
        root.join("config.json"),
    ))));
    let checkpoint = ok(CheckpointIndex::open(CheckpointSource::Manifest(
        root.join("model.safetensors.index.json"),
    )));
    let plan = ok(Qwen4Adapter.build_plan(&config, &checkpoint));
    let device: u64 = 24 << 30;
    let capacity = ok(RuntimeDeviceCapacity::new(
        DeviceStoreCapacity::new(device),
        ActivationStoreCapacity::new(0),
    ));
    let runtime = ok(Runtime::new(
        plan,
        checkpoint,
        HostStoreCapacity::new(8 << 30),
        capacity,
        ReferenceDeviceMemory::with_reported_capacity(device + (4 << 30)),
    ))
    .with_weight_eviction(WeightEvictionPolicy::DecayedFrequency);
    let mut runtime = ok(runtime.with_summation(order));
    let mut state = ok(runtime.new_qwen4_state(ids.len() as u64));
    for (position, token) in ids.iter().take(rows).enumerate() {
        let logits = ok(runtime.run_qwen4_token(
            TokenId::new(u64::from(*token)),
            TokenPosition::new(position as u64),
            &mut state,
        ));
        let line = format!(
            "{position} {:016x} {}",
            logits_digest(&logits),
            argmax(&logits)
        );
        assert_eq!(line, expected[position], "row {position} differs");
    }
    ok(runtime.release_qwen4_state(state));
}

//! Where a Qwen4 token's time goes on ROCm, and whether its logits equal the
//! oracle's. Ignored by default: needs a Qwen4 checkpoint (`ATLAS_QWEN4_ROOT`,
//! default `models/Qwen4-35B-A3B-OBLITERATED`), the GPU to itself and a release
//! build. Run with `--nocapture`; the tables are the result.
//!
//! Passes over prompt `PROMPT` + 8 greedy tokens (12 forward passes), one
//! runtime, so later passes see what earlier ones left resident:
//! cold unprofiled, warm unprofiled, host-side call timing, and a device
//! synchronisation after every launch (which serialises the device).

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use atlas_backend::{DeviceDiscovery, DeviceId, DeviceInfo, DeviceSelection, select_device};
use atlas_backend_rocm::{
    ProfileMode, RocmBackend, RocmDeviceMemory, profile_entries, set_profile_mode,
};
use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_core::{ExecutionTraceId, ModelPlan, Summation, TensorRole, TokenId, TokenPosition};
use atlas_models::{ModelAdapter, qwen4::Qwen4Adapter, qwen4::Qwen4Config};
use atlas_oracle::qwen4::{Precision, Qwen4Model, Summation as OracleSummation};
use atlas_runtime::{
    ActivationStoreCapacity, DeviceStoreCapacity, EmbeddingSource, GenerationControl,
    GenerationObserver, GenerationRequest, GenerationStep, HostStoreCapacity, KvCacheStoreCapacity,
    Runtime, RuntimeDeviceCapacity, StageSynchronization, WeightEvictionPolicy,
    generation_state_bytes,
};
use atlas_testkit::ok;

use super::qwen4_profile_report::{Row, ms, print_families, print_tokens};

const PROMPT: [u32; 5] = [760, 6511, 314, 9338, 369];
const GREEDY_STEPS: usize = 8;
const GIB: u64 = 1 << 30;
// The CLI chat sizing (`atlas-cli/src/chat/capacity.rs`), repeated here.
pub(super) const CLI_CONTEXT_ROWS: u64 = 4096;
const CLI_ACTIVATION_BYTES: u64 = 256 << 20;
const CLI_DEVICE_MARGIN: u64 = GIB;
const CLI_HOST_MARGIN: u64 = 4 * GIB;

pub(super) struct Sizing {
    pub(super) label: &'static str,
    pub(super) host: u64,
    pub(super) device_weights: u64,
    pub(super) activation: u64,
    pub(super) kv: u64,
}

fn root() -> PathBuf {
    match std::env::var("ATLAS_QWEN4_ROOT") {
        Ok(path) => PathBuf::from(path),
        Err(_) => {
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/Qwen4-35B-A3B-OBLITERATED")
        }
    }
}

fn mem_available() -> u64 {
    let text = ok(std::fs::read_to_string("/proc/meminfo"));
    let kib = text
        .lines()
        .find_map(|line| line.strip_prefix("MemAvailable:"))
        .and_then(|rest| {
            rest.trim()
                .trim_end_matches("kB")
                .trim()
                .parse::<u64>()
                .ok()
        });
    kib.expect("MemAvailable in /proc/meminfo") * 1024
}

pub(super) fn device() -> DeviceInfo {
    let devices = ok(RocmBackend::new().enumerate_devices());
    ok(select_device(
        &devices,
        DeviceSelection::Exact(DeviceId::new(atlas_backend_rocm::ROCM_BACKEND, 0)),
    ))
}

/// Sizes as `atlas-cli chat --backend rocm` does for a discrete card (the
/// `MemoryModel::Split` arm of `capacity::budget`).
pub(super) fn cli_sizing(plan: &ModelPlan, device: &DeviceInfo) -> Sizing {
    let free = device
        .total_memory()
        .saturating_sub(device.used_memory().unwrap_or(0));
    let kv = ok(generation_state_bytes(plan, CLI_CONTEXT_ROWS));
    Sizing {
        label: "cli",
        host: mem_available() - CLI_HOST_MARGIN,
        device_weights: free - CLI_ACTIVATION_BYTES - kv - CLI_DEVICE_MARGIN,
        activation: CLI_ACTIVATION_BYTES,
        kv,
    }
}

/// A smaller host store and a 2 GiB device margin.
fn card_sizing(plan: &ModelPlan, device: &DeviceInfo) -> Sizing {
    let free = device
        .total_memory()
        .saturating_sub(device.used_memory().unwrap_or(0));
    let kv = ok(generation_state_bytes(plan, CLI_CONTEXT_ROWS));
    Sizing {
        label: "card (16 GiB host, 2 GiB device margin)",
        host: 16 * GIB,
        device_weights: free - CLI_ACTIVATION_BYTES - kv - 2 * GIB,
        activation: CLI_ACTIVATION_BYTES,
        kv,
    }
}

fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0;
    for (index, value) in logits.iter().enumerate() {
        if *value > logits[best] {
            best = index;
        }
    }
    best as u32
}

/// Teacher-forced prompt then greedy continuation from the oracle: the
/// consumed token per position, the logits after it, and the greedy ids.
pub(super) fn oracle_run(root: &Path) -> (Vec<u32>, Vec<Vec<f32>>, Vec<u32>) {
    oracle_run_in(root, Summation::Sequential)
}

/// `oracle_run` with the oracle in the given summation order.
fn oracle_run_in(root: &Path, summation: Summation) -> (Vec<u32>, Vec<Vec<f32>>, Vec<u32>) {
    let order = match summation {
        Summation::Sequential => OracleSummation::Sequential,
        Summation::Parallel => OracleSummation::Parallel,
    };
    let model = ok(Qwen4Model::open_with(root, Precision::Bf16, order));
    let mut state = model.new_state();
    let (mut tokens, mut all, mut next) = (Vec::new(), Vec::new(), 0);
    for step in 0..PROMPT.len() + GREEDY_STEPS - 1 {
        let token = PROMPT.get(step).copied().unwrap_or(next);
        let out = ok(model.step(&mut state, token, false));
        next = argmax(&out.logits);
        tokens.push(token);
        all.push(out.logits);
    }
    let greedy = all[PROMPT.len() - 1..].iter().map(|l| argmax(l)).collect();
    (tokens, all, greedy)
}

struct Probe {
    mode: ProfileMode,
    rows: Vec<Row>,
    last: Instant,
}

impl Probe {
    fn take_entries(&self) -> Vec<atlas_backend_rocm::ProfileEntry> {
        if self.mode == ProfileMode::Off {
            return Vec::new();
        }
        let entries = profile_entries();
        set_profile_mode(self.mode);
        entries
    }
}

impl GenerationObserver for Probe {
    fn prompt_token(&mut self, position: u64) -> GenerationControl {
        let now = Instant::now();
        if position > 0 {
            let entries = self.take_entries();
            self.rows.push(Row {
                wall: now - self.last,
                summary: None,
                entries,
            });
        }
        self.last = Instant::now();
        GenerationControl::Continue
    }

    fn generated(&mut self, step: &GenerationStep) -> GenerationControl {
        let entries = self.take_entries();
        self.rows.push(Row {
            wall: Duration::from_nanos(
                u64::try_from(step.latency_nanoseconds()).unwrap_or(u64::MAX),
            ),
            summary: Some(step.summary().clone()),
            entries,
        });
        GenerationControl::Continue
    }
}

fn run_pass(
    runtime: &mut Runtime<RocmDeviceMemory>,
    mode: ProfileMode,
    greedy: &[u32],
) -> Vec<Row> {
    set_profile_mode(mode);
    let prompt = PROMPT.iter().map(|t| TokenId::new(u64::from(*t))).collect();
    let request =
        GenerationRequest::from_prompt(ExecutionTraceId::new(1), prompt, GREEDY_STEPS as u64);
    let mut probe = Probe {
        mode,
        rows: Vec::new(),
        last: Instant::now(),
    };
    let outcome = ok(runtime.generate_observed(request, &mut probe));
    set_profile_mode(ProfileMode::Off);
    let ids: Vec<u64> = outcome.tokens().iter().map(|t| t.value()).collect();
    let expected: Vec<u64> = greedy.iter().map(|t| u64::from(*t)).collect();
    assert_eq!(ids, expected, "generation driver greedy ids ({mode:?})");
    assert_eq!(
        probe.rows.len(),
        PROMPT.len() + GREEDY_STEPS - 1,
        "one row per forward pass"
    );
    probe.rows
}

/// Logits of every position against the oracle's, with per-position error.
fn compare_with_oracle(
    runtime: &mut Runtime<RocmDeviceMemory>,
    tokens: &[u32],
    expected: &[Vec<f32>],
    expected_greedy: &[u32],
) {
    let mut state = ok(runtime.new_qwen4_state(tokens.len() as u64));
    let mut greedy = Vec::new();
    let mut all_bits_equal = true;
    println!("== oracle comparison (rocm vs Qwen4Model Bf16)");
    println!("pos  wall_ms  bit_mismatches  max_abs_diff  rocm_argmax oracle_argmax");
    for (position, token) in tokens.iter().enumerate() {
        let started = Instant::now();
        let logits = ok(runtime.run_qwen4_token(
            TokenId::new(u64::from(*token)),
            TokenPosition::new(position as u64),
            &mut state,
        ));
        let wall = started.elapsed();
        assert_eq!(
            logits.len(),
            expected[position].len(),
            "position {position} width"
        );
        let mismatches = logits
            .iter()
            .zip(&expected[position])
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        let max_diff = logits
            .iter()
            .zip(&expected[position])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        all_bits_equal &= mismatches == 0;
        let (mine, theirs) = (argmax(&logits), argmax(&expected[position]));
        if position >= PROMPT.len() - 1 {
            greedy.push(mine);
        }
        println!(
            "{position:>3} {:>8.0} {mismatches:>15} {max_diff:>13.6} {mine:>12} {theirs:>13}",
            ms(wall)
        );
    }
    println!("greedy ids {greedy:?}; all logits bit-equal: {all_bits_equal}");
    assert_eq!(greedy, expected_greedy, "greedy ids");
    ok(runtime.release_qwen4_state(state));
}

fn profile(choose: fn(&ModelPlan, &DeviceInfo) -> Sizing) {
    let root = root();
    // ATLAS_QWEN4_PARALLEL_SUM=1 profiles the parallel summation order (4-bit pack only).
    let summation = match std::env::var("ATLAS_QWEN4_PARALLEL_SUM").as_deref() {
        Ok("1") => Summation::Parallel,
        _ => Summation::Sequential,
    };
    println!("== summation {summation:?}");
    let (tokens, expected, greedy_ids) = oracle_run_in(&root, summation);
    let config_bytes = ok(std::fs::read(root.join("config.json")));
    let config: Qwen4Config = ok(serde_json::from_slice(&config_bytes));
    let checkpoint = ok(CheckpointIndex::open(CheckpointSource::Manifest(
        root.join("model.safetensors.index.json"),
    )));
    let plan = ok(Qwen4Adapter.build_plan(&config, &checkpoint));
    let device = device();
    let sizing = choose(&plan, &device);
    println!(
        "== sizing {}: device total {:.2} GiB used at start {:.2} GiB; host store {:.2} GiB; device weights {:.2} GiB; activations {:.2} GiB; state reservation (4096 rows) {:.3} GiB; model {:?}",
        sizing.label,
        device.total_memory() as f64 / GIB as f64,
        device.used_memory().unwrap_or(0) as f64 / GIB as f64,
        sizing.host as f64 / GIB as f64,
        sizing.device_weights as f64 / GIB as f64,
        sizing.activation as f64 / GIB as f64,
        sizing.kv as f64 / GIB as f64,
        device.kind().memory_model(),
    );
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
    if summation == Summation::Parallel {
        ok(runtime.set_summation(summation));
    }
    let preload = ok(runtime.preload_required_weights());
    println!(
        "== preload: {} groups, {:.0} MiB read, {:.0} MiB h2d, {:.0} ms",
        preload.groups,
        preload.checkpoint_bytes as f64 / (1 << 20) as f64,
        preload.h2d_bytes as f64 / (1 << 20) as f64,
        preload.elapsed_nanoseconds as f64 / 1e6
    );
    let packed = runtime.plan().weight_groups().any(|group| {
        group
            .members()
            .any(|member| member.role() == TensorRole::ExpertGateUpTensorScale)
    });
    if packed {
        let resident = ok(runtime.preload_routed_weights());
        println!(
            "== resident: {} groups, {:.0} MiB h2d, {:.0} ms",
            resident.groups,
            resident.h2d_bytes as f64 / (1 << 20) as f64,
            resident.elapsed_nanoseconds as f64 / 1e6
        );
    }
    let cold = run_pass(&mut runtime, ProfileMode::Off, &greedy_ids);
    print_tokens("pass 1: unprofiled, cold stores", &cold);
    let warm = run_pass(&mut runtime, ProfileMode::Off, &greedy_ids);
    print_tokens("pass 2: unprofiled, same tokens again", &warm);
    let calls = run_pass(&mut runtime, ProfileMode::Calls, &greedy_ids);
    print_tokens("pass 3: host-side call timing", &calls);
    print_families(
        "pass 3 (host-side call time, asynchronous work excluded)",
        &calls,
    );
    let synced = run_pass(&mut runtime, ProfileMode::Synchronized, &greedy_ids);
    print_tokens("pass 4: sync after every launch", &synced);
    print_families("pass 4 (synchronised launches)", &synced);
    compare_with_oracle(&mut runtime, &tokens, &expected, &greedy_ids);
}

#[test]
#[ignore = "requires ROCm, ATLAS_QWEN4_ROOT (local Qwen4 checkpoint) and the GPU to itself; run in release with --nocapture"]
fn qwen4_rocm_profile_cli_sizing() {
    profile(cli_sizing);
}

#[test]
#[ignore = "requires ROCm, ATLAS_QWEN4_ROOT (local Qwen4 checkpoint) and the GPU to itself; run in release with --nocapture"]
fn qwen4_rocm_profile_card_sizing() {
    profile(card_sizing);
}

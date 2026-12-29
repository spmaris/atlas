//! Qwen4 through `Runtime` on a tiny synthetic checkpoint: bit-equal to the
//! oracle, generation against the token loop, state lifetime, sizing and
//! weight eviction.

use std::collections::BTreeSet;
use std::path::Path;

use atlas_backend::{DeviceMemoryOperation, FAST_LARGE_ROUTED_ROWS, large_routed_scratch_bytes};
use atlas_backend_cpu::{
    DeviceMemoryOutcome, ReferenceDeviceMemory, ReferenceFaultPlan, ReferenceMemoryProbe,
    ReleaseKind,
};
use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_core::{ExecutionTraceId, ModelPlan, TokenId, TokenPosition};
use atlas_models::{ModelAdapter, qwen4::Qwen4Adapter, qwen4::Qwen4Config};
use atlas_oracle::qwen4::{Precision, Qwen4Model};
use atlas_runtime::{
    ActivationStoreCapacity, DeviceStoreCapacity, GenerationError, GenerationOutcome,
    GenerationRequest, HostStoreCapacity, KvCacheStoreCapacity, PROMPT_CHUNK_ROWS, Qwen4State,
    Runtime, RuntimeDeviceCapacity, RuntimeError, WeightEvictionPolicy, generation_state_bytes,
    logits_digest, select_next_token,
};
use atlas_testkit::ok;
use atlas_testkit::qwen4_fixture::{
    tiny_config_json, write_int8_qwen4_checkpoint, write_packed_qwen4_checkpoint,
    write_qwen4_checkpoint,
};

const PROMPT: [u64; 4] = [3, 7, 1, 12];
const NEW_TOKENS: u64 = 4;
const ROWS: u64 = 8;
pub(super) const BIG: u64 = 1 << 24;
const STATE_BYTES: u64 = 1 << 22;

pub(super) type Rt = Runtime<ReferenceDeviceMemory>;

pub(super) struct Fixture {
    _directory: tempfile::TempDir,
    pub(super) root: std::path::PathBuf,
}

pub(super) fn fixture(json: &serde_json::Value) -> Fixture {
    let directory = ok(tempfile::tempdir());
    ok(write_qwen4_checkpoint(directory.path(), json));
    Fixture {
        root: directory.path().to_path_buf(),
        _directory: directory,
    }
}

/// The tiny model whose dense matrices named by `only` (all when empty) are int8.
fn int8_fixture(only: &[&str]) -> Fixture {
    let directory = ok(tempfile::tempdir());
    ok(write_int8_qwen4_checkpoint(
        directory.path(),
        &tiny_config_json(),
        only,
    ));
    Fixture {
        root: directory.path().to_path_buf(),
        _directory: directory,
    }
}

/// The tiny model with 4-bit packed experts (widths a multiple of the 16
/// column scale block).
pub(super) fn packed_fixture() -> Fixture {
    let mut json = tiny_config_json();
    json["text_config"]["hidden_size"] = serde_json::json!(32);
    json["text_config"]["moe_intermediate_size"] = serde_json::json!(16);
    json["text_config"]["shared_expert_intermediate_size"] = serde_json::json!(16);
    let directory = ok(tempfile::tempdir());
    ok(write_packed_qwen4_checkpoint(directory.path(), &json));
    Fixture {
        root: directory.path().to_path_buf(),
        _directory: directory,
    }
}

pub(super) fn runtime(
    root: &Path,
    device: u64,
    faults: ReferenceFaultPlan,
) -> (Rt, ReferenceMemoryProbe) {
    let config: Qwen4Config = ok(serde_json::from_slice(&ok(std::fs::read(
        root.join("config.json"),
    ))));
    let checkpoint = ok(CheckpointIndex::open(CheckpointSource::Manifest(
        root.join("model.safetensors.index.json"),
    )));
    let plan = ok(Qwen4Adapter.build_plan(&config, &checkpoint));
    let capacity = ok(ok(RuntimeDeviceCapacity::new(
        DeviceStoreCapacity::new(device),
        ActivationStoreCapacity::new(0),
    ))
    .with_kv_caches(KvCacheStoreCapacity::new(STATE_BYTES)));
    let memory = ReferenceDeviceMemory::with_reported_capacity_and_fault_plan(
        device + STATE_BYTES + BIG,
        faults,
    );
    let probe = memory.probe();
    let runtime = ok(Runtime::new(
        plan,
        checkpoint,
        HostStoreCapacity::new(BIG),
        capacity,
        memory,
    ))
    .with_weight_eviction(WeightEvictionPolicy::DecayedFrequency);
    (runtime, probe)
}

fn request(prompt: &[u64], new_tokens: u64) -> GenerationRequest {
    GenerationRequest::from_prompt(
        ExecutionTraceId::new(0),
        prompt.iter().map(|id| TokenId::new(*id)).collect(),
        new_tokens,
    )
    .with_logits_digests(true)
}

/// Teacher-forced prompt then greedy continuation through `run_qwen4_token`:
/// the consumed token and the logits after it, per position.
fn token_loop(runtime: &mut Rt, rows: u64) -> (Vec<u64>, Vec<Vec<f32>>) {
    let mut state = ok(runtime.new_qwen4_state(rows));
    let (mut consumed, mut all) = (Vec::new(), Vec::new());
    let mut input = TokenId::new(PROMPT[0]);
    for position in 0..rows - 1 {
        input = match PROMPT.get(position as usize) {
            Some(id) => TokenId::new(*id),
            None => input,
        };
        consumed.push(input.value());
        let logits = ok(runtime.run_qwen4_token(input, TokenPosition::new(position), &mut state));
        input = ok(select_next_token(&logits));
        all.push(logits);
    }
    ok(runtime.release_qwen4_state(state));
    (consumed, all)
}

pub(super) fn generated(runtime: &mut Rt) -> GenerationOutcome {
    ok(runtime.generate(request(&PROMPT, NEW_TOKENS)))
}

#[test]
fn generation_equals_the_token_loop_bit_for_bit() {
    let f = fixture(&tiny_config_json());
    let (mut runtime, _) = runtime(&f.root, BIG, ReferenceFaultPlan::new());
    let (_, logits) = token_loop(&mut runtime, ROWS);
    let outcome = generated(&mut runtime);
    assert_eq!(outcome.steps().len(), NEW_TOKENS as usize);
    for (index, step) in outcome.steps().iter().enumerate() {
        let expected = &logits[PROMPT.len() - 1 + index];
        assert_eq!(
            step.logits_digest(),
            Some(logits_digest(expected)),
            "step {index}"
        );
        assert_eq!(
            Some(step.selected_token()),
            select_next_token(expected).ok()
        );
        assert_eq!(outcome.tokens()[index], step.selected_token());
    }
}

#[test]
fn runtime_logits_equal_the_oracle_in_bf16() {
    runtime_logits_equal_the_oracle(&fixture(&tiny_config_json()));
}

#[test]
fn packed_experts_logits_equal_the_oracle_in_bf16() {
    runtime_logits_equal_the_oracle(&packed_fixture());
}

#[test]
fn int8_dense_logits_equal_the_oracle_in_bf16() {
    runtime_logits_equal_the_oracle(&int8_fixture(&[]));
}

#[test]
fn int8_subsets_logits_equal_the_oracle_in_bf16() {
    for only in [
        &["lm_head"][..],
        &["linear_attn", "self_attn"],
        &["input_mix_weight", "key_proj", "value_proj"],
        &["mlp.gate", "shared_expert."],
        &["in_proj_qkv", "q_proj"],
    ] {
        runtime_logits_equal_the_oracle(&int8_fixture(only));
    }
}

#[test]
fn int8_generation_equals_the_token_loop_bit_for_bit() {
    let f = int8_fixture(&[]);
    let (mut runtime, _) = runtime(&f.root, BIG, ReferenceFaultPlan::new());
    let (_, logits) = token_loop(&mut runtime, ROWS);
    let outcome = generated(&mut runtime);
    assert_eq!(outcome.steps().len(), NEW_TOKENS as usize);
    for (index, step) in outcome.steps().iter().enumerate() {
        let expected = &logits[PROMPT.len() - 1 + index];
        assert_eq!(
            step.logits_digest(),
            Some(logits_digest(expected)),
            "step {index}"
        );
    }
}

fn runtime_logits_equal_the_oracle(f: &Fixture) {
    let (mut runtime, _) = runtime(&f.root, BIG, ReferenceFaultPlan::new());
    let (consumed, logits) = token_loop(&mut runtime, ROWS);
    assert!(logits.len() >= 6);
    let oracle = ok(Qwen4Model::open(&f.root, Precision::Bf16));
    let mut state = oracle.new_state();
    for (position, token) in consumed.iter().enumerate() {
        let expected = ok(oracle.step(&mut state, *token as u32, false)).logits;
        assert_eq!(logits[position].len(), expected.len());
        let first = logits[position]
            .iter()
            .zip(&expected)
            .position(|(a, b)| a.to_bits() != b.to_bits());
        assert_eq!(first, None, "position {position}: first logit bit mismatch");
    }
}

/// Serials allocated since `from` that were not explicitly released.
pub(super) fn unreleased_since(probe: &ReferenceMemoryProbe, from: usize) -> BTreeSet<String> {
    let events = ok(probe.events());
    let mut live = BTreeSet::new();
    for event in &events[from..] {
        let Some(serial) = event.allocation() else {
            continue;
        };
        let key = format!("{serial:?}");
        match (event.operation(), event.outcome()) {
            (DeviceMemoryOperation::Allocate, DeviceMemoryOutcome::Completed) => {
                live.insert(key);
            }
            (DeviceMemoryOperation::Release, DeviceMemoryOutcome::Completed)
                if event.release_kind() == Some(ReleaseKind::Explicit) =>
            {
                live.remove(&key);
            }
            _ => {}
        }
    }
    live
}

#[test]
fn state_is_released_through_the_backend_on_success() {
    let f = fixture(&tiny_config_json());
    let (mut runtime, probe) = runtime(&f.root, BIG, ReferenceFaultPlan::new());
    generated(&mut runtime);
    let from = ok(probe.events()).len();
    generated(&mut runtime);
    assert!(ok(probe.events()).len() > from);
    assert!(unreleased_since(&probe, from).is_empty());
    assert!(runtime.kv_cache_store().resident_ids().is_empty());
    assert_eq!(runtime.kv_cache_store().available_bytes(), STATE_BYTES);
}

#[test]
fn state_is_released_through_the_backend_on_an_injected_failure() {
    let f = fixture(&tiny_config_json());
    let (mut counted, probe) = runtime(&f.root, BIG, ReferenceFaultPlan::new());
    let populates = |probe: &ReferenceMemoryProbe| {
        ok(probe.operations())
            .iter()
            .filter(|operation| **operation == DeviceMemoryOperation::PopulateFromHost)
            .count() as u64
    };
    generated(&mut counted);
    let warm = populates(&probe);
    generated(&mut counted);
    let total = populates(&probe);
    // The faulted runtime fails halfway through its second generation.
    let (mut runtime, probe) = runtime(
        &f.root,
        BIG,
        ReferenceFaultPlan::new().fail_populate_on_call(warm + (total - warm) / 2),
    );
    generated(&mut runtime);
    let from = ok(probe.events()).len();
    match runtime.generate(request(&PROMPT, NEW_TOKENS)) {
        Err(RuntimeError::Generation(error)) => {
            assert!(matches!(*error, GenerationError::StepFailed { .. }));
        }
        other => panic!("expected a step failure, got {other:?}"),
    }
    assert!(ok(probe.events()).len() > from);
    assert!(unreleased_since(&probe, from).is_empty());
    assert!(runtime.kv_cache_store().resident_ids().is_empty());
    assert_eq!(runtime.kv_cache_store().available_bytes(), STATE_BYTES);
}

#[test]
fn a_request_beyond_the_context_limit_is_refused() {
    let mut json = tiny_config_json();
    json["text_config"]["max_position_embeddings"] = serde_json::json!(ROWS);
    let f = fixture(&json);
    let (mut runtime, probe) = runtime(&f.root, BIG, ReferenceFaultPlan::new());
    let before = ok(probe.events()).len();
    match runtime.generate(request(&[1, 2, 3, 4, 5, 6], 3)) {
        Err(RuntimeError::Generation(error)) => match *error {
            GenerationError::ContextLimit { rows, limit } => {
                assert_eq!((rows, limit), (9, ROWS));
            }
            other => panic!("unexpected generation error {other:?}"),
        },
        other => panic!("expected the context refusal, got {other:?}"),
    }
    assert_eq!(ok(probe.events()).len(), before);
    ok(runtime.generate(request(&[1, 2, 3, 4, 5, 6], 2)));
}

/// What a reservation holds for the grouped experts, at any row count, once
/// the default prompt chunk is large enough to use them.
fn large_experts_bytes(plan: &ModelPlan) -> u64 {
    if PROMPT_CHUNK_ROWS < FAST_LARGE_ROUTED_ROWS as u64 {
        return 0;
    }
    let operations = plan.operations();
    let hidden = operations
        .iter()
        .find_map(|operation| operation.low_rank_hyper_connection())
        .map(|mix| mix.hidden());
    let top_k = operations
        .iter()
        .filter_map(|operation| operation.routed_weight_groups())
        .map(|routed| routed.max_active())
        .max();
    match (hidden, top_k) {
        (Some(hidden), Some(top_k)) => {
            large_routed_scratch_bytes(top_k, hidden, PROMPT_CHUNK_ROWS as usize).unwrap_or(0)
        }
        _ => 0,
    }
}

#[test]
fn reserved_state_bytes_equal_the_allocated_state() {
    let f = fixture(&tiny_config_json());
    let (mut runtime, _) = runtime(&f.root, BIG, ReferenceFaultPlan::new());
    let mut chunk_row = None;
    let large = large_experts_bytes(runtime.plan());
    for rows in [1, 5, ROWS] {
        let state = ok(runtime.new_qwen4_state(rows));
        let reserved = ok(generation_state_bytes(runtime.plan(), rows));
        let extra = reserved - state.state_bytes() - large;
        let chunk_rows = rows.min(PROMPT_CHUNK_ROWS) - 1;
        let per_row = match chunk_rows {
            0 => 0,
            n => *chunk_row.get_or_insert(extra / n),
        };
        assert_eq!(extra, per_row * chunk_rows, "rows {rows}");
        ok(runtime.release_qwen4_state(state));
    }
    assert!(chunk_row.is_some_and(|bytes| bytes > 0));
}

#[test]
fn a_state_of_another_plan_is_a_typed_error() {
    let f = fixture(&tiny_config_json());
    let mut small = tiny_config_json();
    small["text_config"]["num_hidden_layers"] = 3.into();
    small["text_config"]["layer_types"] =
        serde_json::json!(["linear_attention", "linear_attention", "full_attention"]);
    let g = fixture(&small);
    let (mut runtime, _) = runtime(&f.root, BIG, ReferenceFaultPlan::new());
    let (mut other, _) = runtime_for(&g);
    let mut foreign: Qwen4State<_> = ok(other.new_qwen4_state(ROWS));
    match runtime.run_qwen4_token(TokenId::new(1), TokenPosition::new(0), &mut foreign) {
        Err(RuntimeError::Qwen4StateMismatch(mismatch)) => {
            assert_ne!(mismatch.layers, mismatch.operations);
        }
        other => panic!("expected the state mismatch, got {other:?}"),
    }
    ok(other.release_qwen4_state(foreign));
}

fn runtime_for(f: &Fixture) -> (Rt, ReferenceMemoryProbe) {
    runtime(&f.root, BIG, ReferenceFaultPlan::new())
}

#[test]
fn eviction_under_a_small_device_store_keeps_the_logits() {
    let f = fixture(&tiny_config_json());
    let (mut roomy, _) = runtime(&f.root, BIG, ReferenceFaultPlan::new());
    let expected = generated(&mut roomy);
    let resident = roomy.device_store().resident_bytes();
    let (mut tight, _) = runtime(&f.root, resident * 9 / 10, ReferenceFaultPlan::new());
    let outcome = generated(&mut tight);
    assert_eq!(outcome.tokens(), expected.tokens());
    for (a, b) in outcome.steps().iter().zip(expected.steps()) {
        assert_eq!(a.logits_digest(), b.logits_digest());
    }
    let evictions: u64 = outcome
        .steps()
        .iter()
        .map(|step| step.summary().device_evictions)
        .sum();
    assert!(evictions > 0, "the small store never evicted");
}

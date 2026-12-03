#![allow(
    dead_code,
    reason = "shared support files are included whole; this target uses a subset"
)]

use std::fs;

use atlas_backend::{DeviceMemoryOperation, NumericalExecutionOperation, NumericalPrimitive};
use atlas_backend_cpu::{ReferenceDeviceMemory, ReferenceFaultPlan};
use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_core::{ExecutionContext, ExecutionTraceId, TokenId, TokenPosition};
use atlas_models::{
    ModelAdapter,
    synthetic::{SyntheticMoeAdapter, SyntheticMoeConfig},
};
use atlas_runtime::{
    ActivationStoreCapacity, DeviceStoreCapacity, GenerationError, GenerationRequest,
    HostStoreCapacity, KvAttentionError, KvCacheStoreCapacity, OperationInput, Runtime,
    RuntimeDeviceCapacity, RuntimeError, SchedulerAction, SchedulerActionOutcome, logits_digest,
};

use atlas_testkit::forward_fixture::*;
use atlas_testkit::ok;
include!("support/forward_oracle.rs");

pub(crate) const TRACE: u64 = 7300;
pub(crate) const INITIAL: u64 = 3;
/// Bytes of one token's KV rows over both layers: 2 planes * 8 floats * 4 bytes
/// per layer per row.
pub(crate) const KV_ROW_BYTES: u64 = 2 * 2 * 8 * 4;
pub(crate) const ACTIVATIONS: u64 = 1024;

pub(crate) type Rt = Runtime<ReferenceDeviceMemory>;

pub(crate) fn runtime_with(
    weights: Option<&std::collections::BTreeMap<String, Vec<f32>>>,
    activations: u64,
    kv_bytes: u64,
    faults: ReferenceFaultPlan,
) -> (tempfile::TempDir, Rt) {
    let config = SyntheticMoeConfig::tiny();
    let (dir, mut checkpoint, _) = build_synthetic_checkpoint(&config);
    if let Some(weights) = weights {
        let mut header = serde_json::Map::new();
        let mut payload = Vec::new();
        for (name, shape) in synthetic_tensor_declarations(&config) {
            let start = payload.len();
            for value in &weights[&name] {
                payload.extend_from_slice(&value.to_le_bytes());
            }
            header.insert(
                name,
                serde_json::json!({
                    "dtype": "F32",
                    "shape": shape,
                    "data_offsets": [start, payload.len()]
                }),
            );
        }
        let header_bytes = ok(serde_json::to_vec(&header));
        let mut file = (header_bytes.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(&header_bytes);
        file.extend_from_slice(&payload);
        let path = dir.path().join("override.safetensors");
        ok(fs::write(&path, file));
        checkpoint = ok(CheckpointIndex::open(CheckpointSource::SingleFile(path)));
    }
    let plan = ok(SyntheticMoeAdapter.build_plan(&config, &checkpoint));
    let capacity = ok(ok(RuntimeDeviceCapacity::new(
        DeviceStoreCapacity::new(65536),
        ActivationStoreCapacity::new(activations),
    ))
    .with_kv_caches(KvCacheStoreCapacity::new(kv_bytes)));
    let backend = ReferenceDeviceMemory::with_reported_capacity_and_fault_plan(
        65536 + activations + kv_bytes + 4096,
        faults,
    );
    let runtime = ok(Runtime::new(
        plan,
        checkpoint,
        HostStoreCapacity::new(65536),
        capacity,
        backend,
    ));
    (dir, runtime)
}

fn request(count: u64) -> GenerationRequest {
    GenerationRequest::new(
        ExecutionTraceId::new(TRACE),
        TokenId::new(INITIAL),
        TokenPosition::new(0),
        count,
    )
}

/// Weights whose language-model head is replaced by a fixed pseudo-random
/// table. With the stock head every selection is token 11; this head gives a
/// run whose tokens change, so feeding the selection back is observable.
pub(crate) fn varied_head_weights() -> std::collections::BTreeMap<String, Vec<f32>> {
    let config = SyntheticMoeConfig::tiny();
    let (_dir, _checkpoint, mut weights) = build_synthetic_checkpoint(&config);
    let head = weights.get_mut("lm_head.weight").expect("lm_head");
    for (i, w) in head.iter_mut().enumerate() {
        let x = (i as u32)
            .wrapping_mul(2_654_435_761)
            .wrapping_mul(2_246_822_519);
        *w = ((x >> 8) % 2001) as f32 / 1000.0 - 1.0;
    }
    weights
}

struct ReferenceStep {
    input: u64,
    token: u64,
    logit: f32,
    logit_without_past: f32,
    experts: [Vec<usize>; 2],
}

fn reference_run(
    weights: &std::collections::BTreeMap<String, Vec<f32>>,
    count: u64,
) -> Vec<ReferenceStep> {
    let mut past = [Vec::new(), Vec::new()];
    let mut input = INITIAL;
    let mut steps = Vec::new();
    for position in 0..count {
        let with = run_independent_cpu_oracle_with_past(weights, input, position, &mut past);
        let without = run_independent_cpu_oracle(weights, input, position);
        let token = with.selected_token.value();
        steps.push(ReferenceStep {
            input,
            token,
            logit: with.logits[token as usize],
            logit_without_past: without.logits[token as usize],
            experts: [
                with.layer_selected_experts[0].iter().map(|e| e.0).collect(),
                with.layer_selected_experts[1].iter().map(|e| e.0).collect(),
            ],
        });
        input = token;
    }
    steps
}

pub(crate) fn memory_events(runtime: &Rt) -> usize {
    ok(runtime.device_memory().probe().events()).len()
}

pub(crate) fn assert_clean(runtime: &Rt) {
    assert_eq!(runtime.kv_cache_store().resident_ids(), vec![]);
    assert_eq!(runtime.kv_cache_store().resident_bytes(), 0);
    assert_eq!(runtime.kv_cache_store().reserved_bytes(), 0);
    assert_eq!(runtime.activation_store().resident_bytes(), 0);
    assert_eq!(runtime.activation_store().reserved_bytes(), 0);
}

#[test]
fn generation_matches_an_independent_reference_that_attends_over_the_past() {
    let weights = varied_head_weights();
    let count = 6;
    let reference = reference_run(&weights, count);
    // The pinned sequence, derived by the independent reference from
    // initial token 3: it changes tokens, so feedback is observable.
    let pinned = [5_u64, 5, 5, 0, 5, 5];
    assert_eq!(
        reference.iter().map(|r| r.token).collect::<Vec<_>>(),
        pinned
    );
    let (_dir, mut runtime) = runtime_with(
        Some(&weights),
        ACTIVATIONS,
        count * KV_ROW_BYTES,
        ReferenceFaultPlan::new(),
    );
    let outcome = ok(runtime.generate(request(count)));
    assert_eq!(
        outcome.tokens(),
        pinned.map(TokenId::new).as_slice(),
        "tokens"
    );
    assert_eq!(outcome.steps().len(), count as usize);
    let mut seen: [std::collections::BTreeSet<usize>; 2] = Default::default();
    let mut cache_used = 0;
    let mut checkpoint = 0_u64;
    let mut h2d = 0_u64;
    for (i, (step, expected)) in outcome.steps().iter().zip(&reference).enumerate() {
        assert_eq!(step.position(), TokenPosition::new(i as u64));
        assert_eq!(step.input_token(), TokenId::new(expected.input));
        assert_eq!(step.selected_token(), TokenId::new(expected.token));
        assert!(
            (step.selected_logit() - expected.logit).abs() < 1e-5,
            "step {i}: {} vs {}",
            step.selected_logit(),
            expected.logit
        );
        if (expected.logit - expected.logit_without_past).abs() > 1e-3 {
            assert!((step.selected_logit() - expected.logit_without_past).abs() > 1e-3);
            cache_used += 1;
        }
        assert_eq!(step.kv_committed_rows(), i as u64 + 1);
        assert_eq!(step.kv_capacity_rows(), count);
        let summary = step.summary();
        assert_eq!(
            summary.execution.execution_trace_id(),
            ExecutionTraceId::new(TRACE)
        );
        assert_eq!(summary.execution.token_id(), TokenId::new(expected.input));
        assert_eq!(
            summary.execution.token_position(),
            TokenPosition::new(i as u64)
        );
        assert!(!summary.failed);
        let mut warm = 0;
        let mut cold = 0;
        for (layer_seen, layer_experts) in seen.iter_mut().zip(&expected.experts) {
            for expert in layer_experts {
                if layer_seen.insert(*expert) {
                    cold += 1;
                } else {
                    warm += 1;
                }
            }
        }
        assert_eq!(summary.storage_hits, cold, "step {i} storage hits");
        assert_eq!(summary.vram_hits, warm, "step {i} vram hits");
        assert_eq!(summary.ram_hits, 0);
        checkpoint += summary.checkpoint_bytes;
        h2d += summary.h2d_bytes;
    }
    assert!(
        cache_used >= 1,
        "no step distinguishes the past from no past"
    );
    // Exact bytes: step 0 loads every non-expert group and its experts, later
    // steps load only newly selected experts.
    let bytes: Vec<u64> = outcome
        .steps()
        .iter()
        .map(|s| s.summary().checkpoint_bytes)
        .collect();
    assert_eq!(bytes[0], 6752);
    assert_eq!(bytes.iter().sum::<u64>(), checkpoint);
    assert_eq!(outcome.checkpoint_bytes(), checkpoint);
    assert_eq!(outcome.h2d_bytes(), h2d);
    assert_eq!(outcome.kv_cache_bytes(), count * KV_ROW_BYTES);
    assert!(outcome.total_nanoseconds() > 0);
    assert!(outcome.steps().iter().all(|s| s.latency_nanoseconds() > 0));
    assert_clean(&runtime);
}

#[test]
fn the_stock_head_selects_one_token_but_the_logits_still_depend_on_the_past() {
    let config = SyntheticMoeConfig::tiny();
    let (_dir, _checkpoint, weights) = build_synthetic_checkpoint(&config);
    let reference = reference_run(&weights, 5);
    // Every selection is token 11: the token sequence alone cannot show that
    // the cache is used, the logits can.
    assert_eq!(
        reference.iter().map(|r| r.token).collect::<Vec<_>>(),
        [11; 5]
    );
    let (_dir, mut runtime) = runtime_with(
        None,
        ACTIVATIONS,
        5 * KV_ROW_BYTES,
        ReferenceFaultPlan::new(),
    );
    let outcome = ok(runtime.generate(request(5)));
    assert_eq!(outcome.tokens(), [TokenId::new(11); 5].as_slice());
    let tier_counts: Vec<(u64, u64, u64, u64)> = outcome
        .steps()
        .iter()
        .map(|s| {
            let m = s.summary();
            (m.storage_hits, m.ram_hits, m.vram_hits, m.checkpoint_bytes)
        })
        .collect();
    assert_eq!(
        tier_counts,
        [
            (4, 0, 0, 6752),
            (2, 0, 2, 1536),
            (0, 0, 4, 0),
            (0, 0, 4, 0),
            (0, 0, 4, 0)
        ]
    );
    for (i, (step, expected)) in outcome.steps().iter().zip(&reference).enumerate() {
        assert!(
            (step.selected_logit() - expected.logit).abs() < 1e-5,
            "step {i}"
        );
        if i >= 1 {
            assert!((expected.logit - expected.logit_without_past).abs() > 1e-3);
            assert!((step.selected_logit() - expected.logit_without_past).abs() > 1e-3);
        }
    }
}

#[test]
fn one_token_generation_equals_the_single_token_forward_bit_for_bit() {
    let (_dir, mut generating) =
        runtime_with(None, ACTIVATIONS, KV_ROW_BYTES, ReferenceFaultPlan::new());
    let (_dir2, mut single) =
        runtime_with(None, ACTIVATIONS, KV_ROW_BYTES, ReferenceFaultPlan::new());
    let generated = ok(generating.generate(request(1)));
    let execution = ExecutionContext::new(
        ExecutionTraceId::new(TRACE),
        TokenId::new(INITIAL),
        TokenPosition::new(0),
    );
    let forward = ok(single.execute_single_token_forward(execution));
    let step = &generated.steps()[0];
    assert_eq!(generated.tokens(), [forward.selected_token()].as_slice());
    assert_eq!(
        step.selected_logit().to_bits(),
        forward.selected_logit().to_bits()
    );
    assert_eq!(step.logits_digest(), forward.logits_digest());
    assert_ne!(step.logits_digest(), 0);
    let (a, b) = (step.summary(), forward.summary());
    assert_eq!(
        (
            a.storage_hits,
            a.ram_hits,
            a.vram_hits,
            a.checkpoint_bytes,
            a.h2d_bytes
        ),
        (
            b.storage_hits,
            b.ram_hits,
            b.vram_hits,
            b.checkpoint_bytes,
            b.h2d_bytes
        )
    );
    assert_eq!(step.kv_committed_rows(), 1);
    assert_eq!(step.kv_capacity_rows(), 1);
    assert_eq!(
        step.logits_digest(),
        logits_digest(&forward_logits(&single, forward.logits()))
    );
    let again = ok(generating.generate(request(1)));
    assert_eq!(again.steps()[0].logits_digest(), step.logits_digest());
}

fn forward_logits(runtime: &Rt, id: atlas_core::ActivationId) -> Vec<f32> {
    let activation = runtime.activation_store().activation(id).expect("logits");
    let span = activation.span();
    let bytes = ok(runtime.device_memory().read_allocation_bytes(
        activation.allocations()[span.allocation_index()].allocation(),
        span.offset(),
        span.length(),
    ));
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[test]
fn every_refusal_precedes_backend_memory_work_and_leaves_stores_untouched() {
    let (_dir, mut runtime) = runtime_with(
        None,
        ACTIVATIONS,
        4 * KV_ROW_BYTES,
        ReferenceFaultPlan::new(),
    );
    let before = memory_events(&runtime);
    let start = |position: u64, count: u64| {
        GenerationRequest::new(
            ExecutionTraceId::new(TRACE),
            TokenId::new(INITIAL),
            TokenPosition::new(position),
            count,
        )
    };
    let refused = [
        (request(0), "zero"),
        (start(1, 2), "nonzero start"),
        (start(u64::MAX, 2), "overflow"),
        (request(u64::MAX), "huge count"),
        (request(5), "kv capacity"),
    ];
    let mut kinds = Vec::new();
    for (generation, label) in refused {
        match runtime.generate(generation) {
            Err(RuntimeError::Generation(error)) => kinds.push((label, *error)),
            other => panic!("{label}: expected a generation refusal, got {other:?}"),
        }
        assert_eq!(
            memory_events(&runtime),
            before,
            "{label} touched the backend"
        );
        assert_clean(&runtime);
        assert_eq!(runtime.kv_cache_store().quarantined_bytes(), 0);
    }
    assert!(matches!(kinds[0].1, GenerationError::ZeroTokens));
    assert!(matches!(
        kinds[1].1,
        GenerationError::NonZeroStartPosition { start_position: 1 }
    ));
    assert!(matches!(
        kinds[2].1,
        GenerationError::PositionOverflow {
            start_position: u64::MAX,
            tokens: 2
        }
    ));
    assert!(matches!(
        kinds[3].1,
        GenerationError::KvGeometry { .. } | GenerationError::KvCapacity { .. }
    ));
    assert!(matches!(
        kinds[4].1,
        GenerationError::KvCapacity {
            requested: 640,
            available: 512
        }
    ));
}

#[test]
fn kv_capacity_one_byte_short_is_refused_and_exact_capacity_succeeds() {
    let exact = 3 * KV_ROW_BYTES;
    let (_dir, mut short) = runtime_with(None, ACTIVATIONS, exact - 1, ReferenceFaultPlan::new());
    let before = memory_events(&short);
    match short.generate(request(3)) {
        Err(RuntimeError::Generation(error)) => assert!(matches!(
            *error,
            GenerationError::KvCapacity {
                requested: 384,
                available: 383
            }
        )),
        other => panic!("expected the capacity refusal, got {other:?}"),
    }
    assert_eq!(memory_events(&short), before);
    let (_dir, mut enough) = runtime_with(None, ACTIVATIONS, exact, ReferenceFaultPlan::new());
    let outcome = ok(enough.generate(request(3)));
    assert_eq!(outcome.steps().len(), 3);
    assert_eq!(outcome.kv_cache_bytes(), exact);
    assert_clean(&enough);
}

#[test]
fn activation_capacity_for_one_token_serves_the_whole_run() {
    let (_dir, mut runtime) = runtime_with(None, 160, 8 * KV_ROW_BYTES, ReferenceFaultPlan::new());
    assert_eq!(ok(runtime.generate(request(8))).steps().len(), 8);
    assert_clean(&runtime);
    let (_dir, mut short) = runtime_with(None, 159, 8 * KV_ROW_BYTES, ReferenceFaultPlan::new());
    match short.generate(request(8)) {
        Err(RuntimeError::Generation(error)) => match *error {
            GenerationError::StepFailed {
                completed_steps: 0,
                position: 0,
                primary,
                ..
            } => {
                assert!(matches!(
                    *primary,
                    RuntimeError::InsufficientActivationCapacity { .. }
                ));
            }
            other => panic!("unexpected generation error {other:?}"),
        },
        other => panic!("expected the capacity failure, got {other:?}"),
    }
    assert_clean(&short);
}

fn prepare_attention(runtime: &mut Rt) -> atlas_core::ActivationId {
    let execution = |position| {
        ExecutionContext::new(
            ExecutionTraceId::new(TRACE),
            TokenId::new(INITIAL),
            TokenPosition::new(position),
        )
    };
    let mut input = None;
    for action in ok(runtime.next_actions(
        0,
        Some(OperationInput::Token {
            execution: execution(0),
        }),
        None,
    )) {
        if let SchedulerActionOutcome::Executed { activation, .. } =
            ok(runtime.execute_embedding_scheduler_action(action))
        {
            input = Some(activation);
        }
    }
    let input = input.expect("embedding output");
    for action in ok(runtime.next_actions(
        1,
        Some(OperationInput::Activation {
            execution: execution(0),
            activation: input,
        }),
        None,
    )) {
        if !matches!(action, SchedulerAction::Execute { .. }) {
            ok(runtime.execute_attention_scheduler_action(action));
        }
    }
    input
}

#[test]
fn stepped_dense_attention_without_a_cache_is_refused_past_position_zero() {
    let (_dir, mut runtime) =
        runtime_with(None, ACTIVATIONS, KV_ROW_BYTES, ReferenceFaultPlan::new());
    let input = prepare_attention(&mut runtime);
    let events = memory_events(&runtime);
    let resident = runtime.activation_store().resident_bytes();
    let result = runtime.execute_attention_scheduler_action(SchedulerAction::Execute {
        operation_index: 1,
        input: OperationInput::Activation {
            execution: ExecutionContext::new(
                ExecutionTraceId::new(TRACE),
                TokenId::new(INITIAL),
                TokenPosition::new(1),
            ),
            activation: input,
        },
    });
    match result {
        Err(RuntimeError::KvAttention(error)) => assert!(matches!(
            *error,
            KvAttentionError::CacheRequired {
                operation: 1,
                position: 1
            }
        )),
        other => panic!("expected CacheRequired, got {other:?}"),
    }
    assert_eq!(memory_events(&runtime), events);
    assert_eq!(runtime.activation_store().resident_bytes(), resident);
    assert_eq!(runtime.activation_store().reserved_bytes(), 0);
}

fn failed(runtime: &mut Rt, count: u64) -> GenerationError {
    match runtime.generate(request(count)) {
        Err(RuntimeError::Generation(error)) => *error,
        other => panic!("expected a generation failure, got {other:?}"),
    }
}

#[test]
fn cache_creation_failure_evicts_the_caches_made_before_it() {
    for call in [1_u64, 2] {
        let faults = ReferenceFaultPlan::new().fail_allocate_on_call(call);
        let (_dir, mut runtime) = runtime_with(None, ACTIVATIONS, 4 * KV_ROW_BYTES, faults);
        match failed(&mut runtime, 4) {
            GenerationError::CacheCreation {
                layer,
                cleanup,
                additional_cleanup_failures,
                ..
            } => {
                assert_eq!(u64::from(layer), call - 1);
                assert!(cleanup.is_none());
                assert_eq!(additional_cleanup_failures, 0);
            }
            other => panic!("unexpected {other:?}"),
        }
        assert_clean(&runtime);
        assert_eq!(runtime.kv_cache_store().quarantined_bytes(), 0);
        assert_eq!(ok(runtime.generate(request(4))).steps().len(), 4);
        assert_clean(&runtime);
    }
}

#[test]
fn a_numerical_failure_at_any_token_reports_progress_and_leaves_no_state() {
    // PrefixAttention runs once per layer per token: call 1 is token 0, call
    // 6 is token 2 layer 1, call 10 is the last token's layer 1, after its
    // layer 0 already committed a row that eviction must remove.
    for (call, completed) in [(1_u64, 0_u64), (6, 2), (10, 4)] {
        let faults = ReferenceFaultPlan::new().fail_numerical_on_call(
            NumericalPrimitive::PrefixAttention,
            NumericalExecutionOperation::Execute,
            call,
        );
        let (_dir, mut runtime) = runtime_with(None, ACTIVATIONS, 5 * KV_ROW_BYTES, faults);
        match failed(&mut runtime, 5) {
            GenerationError::StepFailed {
                completed_steps,
                position,
                primary,
                cleanup,
                additional_cleanup_failures,
            } => {
                assert_eq!(
                    (completed_steps, position),
                    (completed, completed),
                    "call {call}"
                );
                assert!(
                    matches!(*primary, RuntimeError::AttentionBackend { .. }),
                    "{primary:?}"
                );
                assert!(cleanup.is_none());
                assert_eq!(additional_cleanup_failures, 0);
            }
            other => panic!("unexpected {other:?}"),
        }
        assert_clean(&runtime);
        assert_eq!(runtime.activation_store().quarantined_bytes(), 0);
        assert_eq!(runtime.kv_cache_store().quarantined_bytes(), 0);
        let again = ok(runtime.generate(request(5)));
        assert_eq!(
            again.tokens(),
            [TokenId::new(11); 5].as_slice(),
            "call {call}"
        );
        assert_clean(&runtime);
    }
}

#[test]
fn a_non_finite_logit_fails_the_step_and_releases_everything() {
    let config = SyntheticMoeConfig::tiny();
    let (_dir, _checkpoint, mut weights) = build_synthetic_checkpoint(&config);
    weights.get_mut("lm_head.weight").expect("lm_head")[7] = f32::NAN;
    let (_dir, mut runtime) = runtime_with(
        Some(&weights),
        ACTIVATIONS,
        3 * KV_ROW_BYTES,
        ReferenceFaultPlan::new(),
    );
    match failed(&mut runtime, 3) {
        GenerationError::StepFailed {
            completed_steps: 0,
            position: 0,
            primary,
            ..
        } => {
            assert!(matches!(
                *primary,
                RuntimeError::NonFiniteLogit {
                    vocabulary_index: 0,
                    ..
                }
            ));
        }
        other => panic!("unexpected {other:?}"),
    }
    assert_clean(&runtime);
}

fn explicit_releases(runtime: &Rt) -> u64 {
    ok(runtime.device_memory().probe().events())
        .iter()
        .filter(|e| e.operation() == DeviceMemoryOperation::Release)
        .count() as u64
}

#[test]
fn a_failed_cache_release_quarantines_its_bytes_and_is_reported() {
    let count = 3;
    let kv = 2 * count * KV_ROW_BYTES;
    // Dry run to learn how many releases a clean run makes; the last two are
    // the two cache evictions, so the second to last is cache 0's.
    let (_dir, mut dry) = runtime_with(None, ACTIVATIONS, kv, ReferenceFaultPlan::new());
    ok(dry.generate(request(count)));
    let releases = explicit_releases(&dry);
    let faults = ReferenceFaultPlan::new().fail_release_on_call(releases - 1);
    let (_dir, mut runtime) = runtime_with(None, ACTIVATIONS, kv, faults);
    match failed(&mut runtime, count) {
        GenerationError::CacheEviction {
            completed_steps,
            additional_failures,
            ..
        } => {
            assert_eq!(completed_steps, count);
            assert_eq!(additional_failures, 0);
        }
        other => panic!("unexpected {other:?}"),
    }
    assert_clean(&runtime);
    // One layer's cache stays withheld: count rows * 64 bytes.
    assert_eq!(
        runtime.kv_cache_store().quarantined_bytes(),
        count * KV_ROW_BYTES / 2
    );
    assert_eq!(
        ok(runtime.generate(request(count))).steps().len(),
        count as usize
    );
    assert_clean(&runtime);
}

#[test]
fn dropping_the_runtime_after_a_failed_generation_releases_every_allocation_once() {
    let faults = ReferenceFaultPlan::new().fail_numerical_on_call(
        NumericalPrimitive::PrefixAttention,
        NumericalExecutionOperation::Execute,
        6,
    );
    let (_dir, mut runtime) = runtime_with(None, ACTIVATIONS, 5 * KV_ROW_BYTES, faults);
    failed(&mut runtime, 5);
    let probe = runtime.device_memory().probe();
    drop(runtime);
    let events = ok(probe.events());
    let mut allocated = std::collections::BTreeSet::new();
    let mut released = Vec::new();
    for event in &events {
        match event.operation() {
            DeviceMemoryOperation::Allocate => {
                allocated.insert(event.allocation().expect("serial").value());
            }
            DeviceMemoryOperation::Release => {
                released.push(event.allocation().expect("serial").value());
            }
            _ => {}
        }
    }
    assert!(!allocated.is_empty());
    let mut sorted = released.clone();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(
        sorted.len(),
        released.len(),
        "an allocation was released twice"
    );
    assert_eq!(
        sorted
            .into_iter()
            .collect::<std::collections::BTreeSet<_>>(),
        allocated
    );
}

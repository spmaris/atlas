use atlas_testkit::deepseek_adapter_fixture as adapter_fixture;
use atlas_testkit::latent_fixture as fixture;

use std::collections::BTreeMap;

use atlas_backend::NumericalPrimitive;
use atlas_backend_cpu::{ReferenceDeviceMemory, ReferenceFaultPlan};
use atlas_core::{
    DynamicBlockFp8Ue8m0Policy, ExecutionTraceId, OutputRounding, QuantizedInputPolicy, TokenId,
    TokenPosition,
};
use atlas_oracle::config::NumericsMode;
use atlas_oracle::sequence::{ForwardSequenceOptions, forward_sequence};
use atlas_runtime::{
    ActivationStoreCapacity, DeviceStoreCapacity, GenerationControl, GenerationError,
    GenerationObserver, GenerationOutcome, GenerationRequest, GenerationStep, GenerationStopReason,
    HostStoreCapacity, KvCacheStoreCapacity, Runtime, RuntimeDeviceCapacity, RuntimeError,
    generation_kv_bytes, generation_kv_geometries, logits_digest,
};
use fixture::ok;

pub(super) const SEED: u64 = 0x5eed_adab;
const POSITIONS: u64 = 40;
const INITIAL: u64 = 3;
const PROMPT: [u64; 6] = [3, 9, 1, 14, 6, 2];
const GENERATED: u64 = 36;

fn qat_policy() -> QuantizedInputPolicy {
    QuantizedInputPolicy::DynamicBlockFp8Ue8m0(ok(DynamicBlockFp8Ue8m0Policy::new(
        128,
        64,
        OutputRounding::Bf16,
    )))
}

pub(super) type Rt = Runtime<ReferenceDeviceMemory>;

pub(super) fn runtime_for(
    t: &adapter_fixture::AdapterTiny,
    policy: Option<QuantizedInputPolicy>,
    faults: ReferenceFaultPlan,
) -> Rt {
    let index = t.index();
    let mut plan = t.plan(&index);
    if let Some(policy) = policy {
        plan = plan.with_quantized_input_policy(policy);
    }
    let capacity = ok(ok(RuntimeDeviceCapacity::new(
        DeviceStoreCapacity::new(1 << 26),
        ActivationStoreCapacity::new(1 << 20),
    ))
    .with_kv_caches(KvCacheStoreCapacity::new(1 << 20)));
    ok(Runtime::new(
        plan,
        index,
        HostStoreCapacity::new(1 << 26),
        capacity,
        ReferenceDeviceMemory::with_reported_capacity_and_fault_plan(1 << 28, faults),
    ))
}

pub(super) fn assert_clean(runtime: &Rt) {
    assert_eq!(runtime.kv_cache_store().resident_bytes(), 0);
    assert_eq!(runtime.kv_cache_store().reserved_bytes(), 0);
    assert_eq!(runtime.kv_cache_store().quarantined_bytes(), 0);
    assert_eq!(runtime.kv_cache_store().resident_ids(), vec![]);
    assert_eq!(runtime.activation_store().resident_bytes(), 0);
    assert_eq!(runtime.activation_store().reserved_bytes(), 0);
    assert_eq!(runtime.activation_store().quarantined_bytes(), 0);
}

fn run(
    t: &adapter_fixture::AdapterTiny,
    policy: Option<QuantizedInputPolicy>,
    request: GenerationRequest,
) -> GenerationOutcome {
    let mut runtime = runtime_for(t, policy, ReferenceFaultPlan::new());
    let outcome = ok(runtime.generate(request));
    assert_clean(&runtime);
    outcome
}

fn assert_steps_match(
    t: &adapter_fixture::AdapterTiny,
    outcome: &GenerationOutcome,
    fed: Vec<u32>,
    first: usize,
    numerics: NumericsMode,
) {
    let expected = ok(forward_sequence(
        &t.oracle,
        &t.args,
        &ForwardSequenceOptions {
            tokens: fed,
            layers: t.args.n_layers,
            numerics,
            pin_routing: BTreeMap::new(),
        },
    ));
    let mut distinct = std::collections::BTreeSet::new();
    for (i, step) in outcome.steps().iter().enumerate() {
        let position = &expected.positions[first + i];
        assert_eq!(step.position(), TokenPosition::new((first + i) as u64));
        assert_eq!(
            step.selected_token().value(),
            u64::from(position.selected_token),
            "position {} selected token",
            first + i
        );
        assert_eq!(
            step.selected_logit().to_bits(),
            position.logits[position.selected_token as usize].to_bits(),
            "position {} selected logit",
            first + i
        );
        assert_eq!(
            step.logits_digest(),
            Some(logits_digest(&position.logits)),
            "position {} logits row (bit-exact digest)",
            first + i
        );
        assert_eq!(step.kv_committed_rows(), (first + i) as u64 + 1);
        distinct.insert(position.selected_token);
    }
    assert!(distinct.len() > 1, "every position selects {distinct:?}");
}

fn compare_generation(policy: Option<QuantizedInputPolicy>, numerics: NumericsMode) {
    let t = adapter_fixture::adapter_tiny(SEED);
    let outcome = run(
        &t,
        policy,
        GenerationRequest::new(
            ExecutionTraceId::new(6330),
            TokenId::new(INITIAL),
            TokenPosition::new(0),
            POSITIONS,
        )
        .with_logits_digests(true),
    );
    assert_eq!(outcome.steps().len(), POSITIONS as usize);
    let mut fed = vec![INITIAL as u32];
    fed.extend(
        outcome.tokens()[..POSITIONS as usize - 1]
            .iter()
            .map(|token| token.value() as u32),
    );
    assert_steps_match(&t, &outcome, fed, 0, numerics);
}

fn compare_prompt(policy: Option<QuantizedInputPolicy>, numerics: NumericsMode) {
    let t = adapter_fixture::adapter_tiny(SEED);
    let prompt: Vec<TokenId> = PROMPT.iter().copied().map(TokenId::new).collect();
    let outcome = run(
        &t,
        policy,
        GenerationRequest::from_prompt(ExecutionTraceId::new(6331), prompt, GENERATED)
            .with_logits_digests(true),
    );
    assert_eq!(outcome.steps().len(), GENERATED as usize);
    // The prompt, then every generated token but the last: 41 positions, so
    // the first group of the ratio-4 layer completes inside the prefill (position
    // 3) and later groups and selections happen during generation.
    let mut fed: Vec<u32> = PROMPT.iter().map(|token| *token as u32).collect();
    fed.extend(
        outcome.tokens()[..GENERATED as usize - 1]
            .iter()
            .map(|token| token.value() as u32),
    );
    assert_steps_match(&t, &outcome, fed, PROMPT.len() - 1, numerics);
}

#[test]
fn indexed_generation_is_bit_exact_with_the_sequence_oracle_in_f32() {
    compare_generation(None, NumericsMode::F32);
}

#[test]
fn indexed_generation_is_bit_exact_with_the_sequence_oracle_under_upstream_qat() {
    compare_generation(Some(qat_policy()), NumericsMode::UpstreamQat);
}

#[test]
fn an_indexed_prompt_crossing_a_group_boundary_is_bit_exact_with_the_oracle_in_f32() {
    compare_prompt(None, NumericsMode::F32);
}

#[test]
fn an_indexed_prompt_crossing_a_group_boundary_is_bit_exact_with_the_oracle_under_upstream_qat() {
    compare_prompt(Some(qat_policy()), NumericsMode::UpstreamQat);
}

#[test]
fn a_prompt_longer_than_the_window_prefills_indexed_selections() {
    let t = adapter_fixture::adapter_tiny(SEED);
    let tokens: Vec<u64> = (0..14).map(|index| (index * 5 + 1) % 16).collect();
    let prompt: Vec<TokenId> = tokens.iter().copied().map(TokenId::new).collect();
    let outcome = run(
        &t,
        Some(qat_policy()),
        GenerationRequest::from_prompt(ExecutionTraceId::new(6332), prompt, 3)
            .with_logits_digests(true),
    );
    let mut fed: Vec<u32> = tokens.iter().map(|token| *token as u32).collect();
    fed.extend(
        outcome.tokens()[..2]
            .iter()
            .map(|token| token.value() as u32),
    );
    assert_steps_match(
        &t,
        &outcome,
        fed,
        tokens.len() - 1,
        NumericsMode::UpstreamQat,
    );
}

struct StopAfter {
    after: usize,
    seen: usize,
}

impl GenerationObserver for StopAfter {
    fn generated(&mut self, _step: &GenerationStep) -> GenerationControl {
        self.seen += 1;
        if self.seen >= self.after {
            GenerationControl::Stop
        } else {
            GenerationControl::Continue
        }
    }
}

#[test]
fn an_observer_stop_inside_an_indexed_run_is_a_bit_exact_prefix_and_evicts_every_cache() {
    let t = adapter_fixture::adapter_tiny(SEED);
    let mut runtime = runtime_for(&t, None, ReferenceFaultPlan::new());
    let mut observer = StopAfter { after: 13, seen: 0 };
    let outcome = ok(runtime.generate_observed(
        GenerationRequest::new(
            ExecutionTraceId::new(6333),
            TokenId::new(INITIAL),
            TokenPosition::new(0),
            POSITIONS,
        )
        .with_logits_digests(true),
        &mut observer,
    ));
    assert_eq!(outcome.stop_reason(), GenerationStopReason::Observer);
    assert_eq!(outcome.steps().len(), 13);
    assert_clean(&runtime);
    let mut fed = vec![INITIAL as u32];
    fed.extend(
        outcome.tokens()[..12]
            .iter()
            .map(|token| token.value() as u32),
    );
    assert_steps_match(&t, &outcome, fed, 0, NumericsMode::F32);
}

#[test]
fn a_fault_in_an_indexed_layer_leaves_the_store_consistent_and_a_fresh_run_exact() {
    let t = adapter_fixture::adapter_tiny(SEED);
    let request = || {
        GenerationRequest::new(
            ExecutionTraceId::new(6334),
            TokenId::new(INITIAL),
            TokenPosition::new(0),
            20,
        )
        .with_logits_digests(true)
    };
    // The indexer score and the row gather run once per token once a compressed
    // row is visible (from position 3 on).
    for (primitive, call) in [
        (NumericalPrimitive::IndexerScore, 5_u64),
        (NumericalPrimitive::IndexerScore, 12),
        (NumericalPrimitive::RowGather, 5),
        (NumericalPrimitive::HadamardFp4, 9),
    ] {
        let faults = ReferenceFaultPlan::new().fail_numerical_on_call(primitive, call);
        let mut runtime = runtime_for(&t, None, faults);
        match runtime.generate(request()) {
            Err(RuntimeError::Generation(error)) => match *error {
                GenerationError::StepFailed {
                    completed_steps,
                    cleanup: None,
                    additional_cleanup_failures: 0,
                    ..
                } => assert!(
                    (1..20).contains(&completed_steps),
                    "{primitive:?} call {call}: {completed_steps} completed steps"
                ),
                other => panic!("{primitive:?} call {call}: unexpected {other:?}"),
            },
            other => panic!("{primitive:?} call {call}: expected a failure, got {other:?}"),
        }
        assert_clean(&runtime);
        let again = ok(runtime.generate(request()));
        assert_clean(&runtime);
        let mut fed = vec![INITIAL as u32];
        fed.extend(
            again.tokens()[..19]
                .iter()
                .map(|token| token.value() as u32),
        );
        assert_steps_match(&t, &again, fed, 0, NumericsMode::F32);
    }
}

/// KV bytes of a `tokens`-row run (under 128, so the ratio-128 layer has no
/// compressed cache yet), from the cache layout in f32: three window caches of
/// `head_dim`; per compressor a pre-pool cache of two planes, `2 * head_dim`
/// wide, and `tokens / 4` compressed rows (the ratio-4 layer's main and indexer
/// head dimensions; the ratio-128 layer's pre-pool is `head_dim` wide).
fn kv_bytes(t: &adapter_fixture::AdapterTiny, tokens: u64) -> u64 {
    let head = t.args.head_dim as u64;
    let index_head = t.args.index_head_dim as u64;
    let windows = 3 * tokens * head;
    let main_4 = 2 * tokens * 2 * head + (tokens / 4) * head;
    let indexer_4 = 2 * tokens * 2 * index_head + (tokens / 4) * index_head;
    let main_128 = 2 * tokens * head;
    4 * (windows + main_4 + indexer_4 + main_128)
}

#[test]
fn the_public_kv_sizing_matches_the_hand_computed_bytes_and_the_refusal() {
    let t = adapter_fixture::adapter_tiny(SEED);
    let index = t.index();
    let plan = t.plan(&index);
    for rows in [1, 3, 4, 5, 40, 127] {
        assert_eq!(ok(generation_kv_bytes(&plan, rows)), kv_bytes(&t, rows));
        let geometries = ok(generation_kv_geometries(&plan, rows));
        let total: u64 = geometries.iter().map(|g| ok(g.total_bytes())).sum();
        assert_eq!(total, kv_bytes(&t, rows));
    }
}

#[test]
fn rows_below_every_ratio_leave_no_compressed_geometry() {
    let t = adapter_fixture::adapter_tiny(SEED);
    let index = t.index();
    let plan = t.plan(&index);
    // Three layer windows plus a pre-pool cache for each of the three compressors.
    let short = ok(generation_kv_geometries(&plan, 3));
    assert_eq!(short.len(), 3 + 3);
    // Four rows complete one group of the ratio-4 layer's two compressors.
    let four = ok(generation_kv_geometries(&plan, 4));
    assert_eq!(four.len(), 3 + 3 + 2);
}

#[test]
fn the_indexer_caches_count_toward_the_kv_capacity_and_a_short_store_is_refused_up_front() {
    let t = adapter_fixture::adapter_tiny(SEED);
    let request = || {
        GenerationRequest::new(
            ExecutionTraceId::new(6335),
            TokenId::new(INITIAL),
            TokenPosition::new(0),
            POSITIONS,
        )
        .with_logits_digests(true)
    };
    let exact = kv_bytes(&t, POSITIONS);
    let sized = {
        let index = t.index();
        ok(generation_kv_bytes(&t.plan(&index), POSITIONS))
    };
    for (capacity, fits) in [(exact - 1, false), (exact, true)] {
        let index = t.index();
        let plan = t.plan(&index);
        let device = ok(ok(RuntimeDeviceCapacity::new(
            DeviceStoreCapacity::new(1 << 26),
            ActivationStoreCapacity::new(1 << 20),
        ))
        .with_kv_caches(KvCacheStoreCapacity::new(capacity)));
        let mut runtime = ok(Runtime::new(
            plan,
            index,
            HostStoreCapacity::new(1 << 26),
            device,
            ReferenceDeviceMemory::with_reported_capacity(1 << 28),
        ));
        let result = runtime.generate(request());
        match (fits, result) {
            (true, Ok(outcome)) => assert_eq!(outcome.steps().len(), POSITIONS as usize),
            (false, Err(RuntimeError::Generation(error))) => assert!(
                matches!(
                    *error,
                    GenerationError::KvCapacity { requested, available }
                        if requested == exact
                            && requested == sized
                            && available == capacity
                ),
                "{error:?}"
            ),
            (fits, other) => panic!("fits {fits}: {other:?}"),
        }
        assert_clean(&runtime);
    }
}

#[test]
fn too_little_activation_capacity_fails_the_step_typed_and_releases_everything() {
    let t = adapter_fixture::adapter_tiny(SEED);
    // The tiny plan's widest live set is a few kilobytes; the gather, the indexer
    // slots and the layer's slots do not fit one kilobyte.
    let index = t.index();
    let plan = t.plan(&index);
    let device = ok(ok(RuntimeDeviceCapacity::new(
        DeviceStoreCapacity::new(1 << 26),
        ActivationStoreCapacity::new(1 << 10),
    ))
    .with_kv_caches(KvCacheStoreCapacity::new(1 << 20)));
    let mut runtime = ok(Runtime::new(
        plan,
        index,
        HostStoreCapacity::new(1 << 26),
        device,
        ReferenceDeviceMemory::with_reported_capacity(1 << 28),
    ));
    match runtime.generate(
        GenerationRequest::new(
            ExecutionTraceId::new(6336),
            TokenId::new(INITIAL),
            TokenPosition::new(0),
            POSITIONS,
        )
        .with_logits_digests(true),
    ) {
        Err(RuntimeError::Generation(error)) => match *error {
            GenerationError::StepFailed { primary, .. } => assert!(
                matches!(
                    *primary,
                    RuntimeError::InsufficientActivationCapacity { .. }
                ),
                "{primary:?}"
            ),
            other => panic!("unexpected {other:?}"),
        },
        other => panic!("expected the capacity failure, got {other:?}"),
    }
    assert_clean(&runtime);
}

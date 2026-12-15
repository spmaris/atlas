use atlas_testkit::deepseek_adapter_fixture as adapter_fixture;
use atlas_testkit::latent_fixture as fixture;

use std::collections::BTreeMap;

use atlas_backend_cpu::ReferenceDeviceMemory;
use atlas_core::{
    DynamicBlockFp8Ue8m0Policy, ExecutionTraceId, OutputRounding, QuantizedInputPolicy, TokenId,
    TokenPosition,
};
use atlas_oracle::config::NumericsMode;
use atlas_oracle::sequence::{ForwardSequenceOptions, forward_sequence};
use atlas_runtime::{
    ActivationStoreCapacity, DeviceStoreCapacity, GenerationOutcome, GenerationRequest,
    HostStoreCapacity, KvCacheStoreCapacity, Runtime, RuntimeDeviceCapacity, logits_digest,
};
use fixture::ok;

const SEED: u64 = 0x5eed_adab;
const POSITIONS: u64 = 24;
const INITIAL: u64 = 3;
const PROMPT: [u64; 6] = [3, 9, 1, 14, 6, 2];
const GENERATED: u64 = 12;

fn qat_policy() -> QuantizedInputPolicy {
    QuantizedInputPolicy::DynamicBlockFp8Ue8m0(ok(DynamicBlockFp8Ue8m0Policy::new(
        128,
        64,
        OutputRounding::Bf16,
    )))
}

fn run(
    t: &adapter_fixture::AdapterTiny,
    policy: Option<QuantizedInputPolicy>,
    request: GenerationRequest,
) -> GenerationOutcome {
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
    let mut runtime = ok(Runtime::new(
        plan,
        index,
        HostStoreCapacity::new(1 << 26),
        capacity,
        ReferenceDeviceMemory::with_reported_capacity(1 << 28),
    ));
    let outcome = ok(runtime.generate(request));
    assert_eq!(runtime.kv_cache_store().resident_bytes(), 0);
    assert_eq!(runtime.kv_cache_store().reserved_bytes(), 0);
    assert_eq!(runtime.activation_store().resident_bytes(), 0);
    assert_eq!(runtime.activation_store().reserved_bytes(), 0);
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
    let t = adapter_fixture::adapter_tiny_compressor_only(SEED);
    let outcome = run(
        &t,
        policy,
        GenerationRequest::new(
            ExecutionTraceId::new(6320),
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
    let t = adapter_fixture::adapter_tiny_compressor_only(SEED);
    let prompt: Vec<TokenId> = PROMPT.iter().copied().map(TokenId::new).collect();
    let outcome = run(
        &t,
        policy,
        GenerationRequest::from_prompt(ExecutionTraceId::new(6321), prompt, GENERATED)
            .with_logits_digests(true),
    );
    assert_eq!(outcome.steps().len(), GENERATED as usize);
    // The prompt, then every generated token but the last: 17 positions, so
    // the group completing at position 7 happens during generation and the one
    // at 15 as well; a prompt longer than 8 would cross it inside the prefill.
    let mut fed: Vec<u32> = PROMPT.iter().map(|token| *token as u32).collect();
    fed.extend(
        outcome.tokens()[..GENERATED as usize - 1]
            .iter()
            .map(|token| token.value() as u32),
    );
    assert_steps_match(&t, &outcome, fed, PROMPT.len() - 1, numerics);
}

#[test]
fn compressor_only_generation_is_bit_exact_with_the_sequence_oracle_in_f32() {
    compare_generation(None, NumericsMode::F32);
}

#[test]
fn compressor_only_generation_is_bit_exact_with_the_sequence_oracle_under_upstream_qat() {
    compare_generation(Some(qat_policy()), NumericsMode::UpstreamQat);
}

#[test]
fn a_prompt_crossing_a_group_boundary_is_bit_exact_with_the_oracle_in_f32() {
    compare_prompt(None, NumericsMode::F32);
}

#[test]
fn a_prompt_crossing_a_group_boundary_is_bit_exact_with_the_oracle_under_upstream_qat() {
    compare_prompt(Some(qat_policy()), NumericsMode::UpstreamQat);
}

#[test]
fn a_prompt_longer_than_a_group_prefills_the_boundary() {
    let t = adapter_fixture::adapter_tiny_compressor_only(SEED);
    let tokens: Vec<u64> = (0..10).map(|index| (index * 5 + 1) % 16).collect();
    let prompt: Vec<TokenId> = tokens.iter().copied().map(TokenId::new).collect();
    let outcome = run(
        &t,
        Some(qat_policy()),
        GenerationRequest::from_prompt(ExecutionTraceId::new(6322), prompt, 3)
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

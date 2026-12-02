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
    ActivationStoreCapacity, DeviceStoreCapacity, GenerationError, GenerationOutcome,
    GenerationRequest, GenerationStopReason, HostStoreCapacity, KvCacheStoreCapacity, Runtime,
    RuntimeDeviceCapacity, RuntimeError, logits_digest,
};
use fixture::ok;

const SEED: u64 = 0x5eed_adab;
const PROMPT: [u64; 5] = [3, 9, 1, 14, 6];
const GENERATED: u64 = 6;

fn qat_policy() -> QuantizedInputPolicy {
    QuantizedInputPolicy::DynamicBlockFp8Ue8m0(ok(DynamicBlockFp8Ue8m0Policy::new(
        128,
        64,
        OutputRounding::Bf16,
    )))
}

fn runtime_for(
    t: &adapter_fixture::AdapterTiny,
    policy: Option<QuantizedInputPolicy>,
) -> Runtime<ReferenceDeviceMemory> {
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
        ReferenceDeviceMemory::with_reported_capacity(1 << 28),
    ))
}

fn run(
    t: &adapter_fixture::AdapterTiny,
    policy: Option<QuantizedInputPolicy>,
    request: GenerationRequest,
) -> GenerationOutcome {
    let mut runtime = runtime_for(t, policy);
    let outcome = ok(runtime.generate(request));
    assert_eq!(runtime.kv_cache_store().resident_bytes(), 0);
    assert_eq!(runtime.kv_cache_store().reserved_bytes(), 0);
    assert_eq!(runtime.activation_store().resident_bytes(), 0);
    assert_eq!(runtime.activation_store().reserved_bytes(), 0);
    outcome
}

fn prompt_of(tokens: &[u64]) -> Vec<TokenId> {
    tokens.iter().copied().map(TokenId::new).collect()
}

#[test]
fn a_one_token_prompt_equals_the_legacy_request_on_the_window_only_model() {
    let t = adapter_fixture::adapter_tiny_window_only(SEED);
    let trace = ExecutionTraceId::new(6310);
    let legacy = run(
        &t,
        None,
        GenerationRequest::new(trace, TokenId::new(3), TokenPosition::new(0), 8),
    );
    let prompted = run(
        &t,
        None,
        GenerationRequest::from_prompt(trace, prompt_of(&[3]), 8),
    );
    assert_eq!(legacy.tokens(), prompted.tokens());
    for (a, b) in legacy.steps().iter().zip(prompted.steps()) {
        assert_eq!(a.selected_logit().to_bits(), b.selected_logit().to_bits());
        assert_eq!(a.logits_digest(), b.logits_digest());
        assert_eq!(a.position(), b.position());
        assert_eq!(a.kv_committed_rows(), b.kv_committed_rows());
    }
    assert_eq!(legacy.kv_cache_bytes(), prompted.kv_cache_bytes());
}

fn compare_prompt_with_the_oracle(policy: Option<QuantizedInputPolicy>, numerics: NumericsMode) {
    let t = adapter_fixture::adapter_tiny_window_only(SEED);
    let outcome = run(
        &t,
        policy,
        GenerationRequest::from_prompt(ExecutionTraceId::new(6311), prompt_of(&PROMPT), GENERATED),
    );
    assert_eq!(outcome.prompt_tokens(), PROMPT.len() as u64);
    assert_eq!(outcome.steps().len(), GENERATED as usize);
    assert_eq!(outcome.tokens().len(), GENERATED as usize);
    let mut tokens: Vec<u32> = PROMPT.iter().map(|t| *t as u32).collect();
    tokens.extend(
        outcome.tokens()[..GENERATED as usize - 1]
            .iter()
            .map(|t| t.value() as u32),
    );
    let expected = ok(forward_sequence(
        &t.oracle,
        &t.args,
        &ForwardSequenceOptions {
            tokens,
            layers: t.args.n_layers,
            numerics,
            pin_routing: BTreeMap::new(),
        },
    ));
    let first = PROMPT.len() - 1;
    for (i, step) in outcome.steps().iter().enumerate() {
        let position = &expected.positions[first + i];
        assert_eq!(step.position(), TokenPosition::new((first + i) as u64));
        assert_eq!(
            step.selected_token().value(),
            u64::from(position.selected_token),
            "step {i} selected token"
        );
        assert_eq!(
            step.selected_logit().to_bits(),
            position.logits[position.selected_token as usize].to_bits(),
            "step {i} selected logit"
        );
        assert_eq!(
            step.logits_digest(),
            logits_digest(&position.logits),
            "step {i} logits row (bit-exact digest)"
        );
        assert_eq!(step.kv_committed_rows(), (first + i) as u64 + 1);
    }
}

#[test]
fn a_five_token_prompt_is_bit_exact_with_the_teacher_forced_oracle_in_f32() {
    compare_prompt_with_the_oracle(None, NumericsMode::F32);
}

#[test]
fn a_five_token_prompt_is_bit_exact_with_the_teacher_forced_oracle_under_upstream_qat() {
    compare_prompt_with_the_oracle(Some(qat_policy()), NumericsMode::UpstreamQat);
}

#[test]
fn a_compressed_latent_layer_refuses_a_multi_token_prompt_before_any_reservation() {
    let t = adapter_fixture::adapter_tiny(SEED);
    let mut runtime = runtime_for(&t, None);
    let result = runtime.generate(GenerationRequest::from_prompt(
        ExecutionTraceId::new(6312),
        prompt_of(&[3, 4]),
        1,
    ));
    assert!(
        matches!(
            &result,
            Err(RuntimeError::Generation(error))
                if matches!(**error, GenerationError::LatentSinkSequence { .. })
        ),
        "{result:?}"
    );
    assert_eq!(runtime.kv_cache_store().resident_bytes(), 0);
    assert_eq!(runtime.kv_cache_store().reserved_bytes(), 0);
    assert_eq!(runtime.activation_store().resident_bytes(), 0);
    assert_eq!(runtime.activation_store().reserved_bytes(), 0);
    assert_eq!(runtime.host_store().resident_bytes(), 0);
}

#[test]
fn a_window_only_stop_token_evicts_every_cache() {
    let t = adapter_fixture::adapter_tiny_window_only(SEED);
    let trace = ExecutionTraceId::new(6313);
    let free = run(
        &t,
        None,
        GenerationRequest::from_prompt(trace, prompt_of(&PROMPT), 8),
    );
    let index =
        (1..free.tokens().len()).find(|k| !free.tokens()[..*k].contains(&free.tokens()[*k]));
    let index = ok(index.ok_or("every step selects the same token"));
    let stop = free.tokens()[index];
    let mut runtime = runtime_for(&t, None);
    let outcome = ok(runtime.generate(
        GenerationRequest::from_prompt(trace, prompt_of(&PROMPT), 8).with_stop_token(stop),
    ));
    assert_eq!(outcome.tokens(), &free.tokens()[..=index]);
    assert_eq!(outcome.stop_reason(), GenerationStopReason::StopToken);
    assert_eq!(runtime.kv_cache_store().resident_bytes(), 0);
    assert_eq!(runtime.kv_cache_store().resident_ids(), vec![]);
}

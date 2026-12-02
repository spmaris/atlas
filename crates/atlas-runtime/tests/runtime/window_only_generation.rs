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
    GenerationRequest, HostStoreCapacity, KvCacheStoreCapacity, Runtime, RuntimeDeviceCapacity,
    RuntimeError, logits_digest,
};
use fixture::ok;

const SEED: u64 = 0x5eed_adab;
const POSITIONS: u64 = 14;
const INITIAL: u64 = 3;

fn qat_policy() -> QuantizedInputPolicy {
    QuantizedInputPolicy::DynamicBlockFp8Ue8m0(ok(DynamicBlockFp8Ue8m0Policy::new(
        128,
        64,
        OutputRounding::Bf16,
    )))
}

fn generate(
    t: &adapter_fixture::AdapterTiny,
    policy: Option<QuantizedInputPolicy>,
    count: u64,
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
    let outcome = ok(runtime.generate(GenerationRequest::new(
        ExecutionTraceId::new(6290),
        TokenId::new(INITIAL),
        TokenPosition::new(0),
        count,
    )));
    assert_eq!(runtime.kv_cache_store().resident_bytes(), 0);
    assert_eq!(runtime.kv_cache_store().reserved_bytes(), 0);
    assert_eq!(runtime.activation_store().resident_bytes(), 0);
    assert_eq!(runtime.activation_store().reserved_bytes(), 0);
    outcome
}

fn compare_with_the_oracle(policy: Option<QuantizedInputPolicy>, numerics: NumericsMode) {
    let t = adapter_fixture::adapter_tiny_window_only(SEED);
    let outcome = generate(&t, policy, POSITIONS);
    assert_eq!(outcome.steps().len(), POSITIONS as usize);
    let mut tokens = vec![INITIAL as u32];
    tokens.extend(
        outcome.tokens()[..POSITIONS as usize - 1]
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
    let mut distinct = std::collections::BTreeSet::new();
    for (p, (step, position)) in outcome.steps().iter().zip(&expected.positions).enumerate() {
        assert_eq!(step.position(), TokenPosition::new(p as u64));
        assert_eq!(
            step.selected_token().value(),
            u64::from(position.selected_token),
            "position {p} selected token"
        );
        assert_eq!(
            step.selected_logit().to_bits(),
            position.logits[position.selected_token as usize].to_bits(),
            "position {p} selected logit"
        );
        assert_eq!(
            step.logits_digest(),
            logits_digest(&position.logits),
            "position {p} logits row (bit-exact digest)"
        );
        assert_eq!(step.kv_committed_rows(), p as u64 + 1);
        distinct.insert(position.selected_token);
    }
    // The window must have mattered: a run that never leaves one token proves little.
    assert!(distinct.len() > 1, "every position selects {distinct:?}");
}

#[test]
fn window_only_generation_is_bit_exact_with_the_sequence_oracle_in_f32() {
    compare_with_the_oracle(None, NumericsMode::F32);
}

#[test]
fn window_only_generation_is_bit_exact_with_the_sequence_oracle_under_upstream_qat() {
    compare_with_the_oracle(Some(qat_policy()), NumericsMode::UpstreamQat);
}

#[test]
fn window_only_generation_is_deterministic_and_its_first_position_matches_one_token() {
    let t = adapter_fixture::adapter_tiny_window_only(SEED);
    let long = generate(&t, None, POSITIONS);
    let one = generate(&t, None, 1);
    assert_eq!(
        long.steps()[0].logits_digest(),
        one.steps()[0].logits_digest()
    );
    assert_eq!(
        long.steps()[0].selected_token(),
        one.steps()[0].selected_token()
    );
    let again = generate(&t, None, POSITIONS);
    assert_eq!(long.tokens(), again.tokens());
}

#[test]
fn a_compressed_latent_layer_refuses_more_than_one_token_before_any_reservation() {
    let t = adapter_fixture::adapter_tiny(SEED);
    let index = t.index();
    let plan = t.plan(&index);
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
    let result = runtime.generate(GenerationRequest::new(
        ExecutionTraceId::new(6291),
        TokenId::new(INITIAL),
        TokenPosition::new(0),
        2,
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
    assert_eq!(runtime.host_store().resident_bytes(), 0);
}

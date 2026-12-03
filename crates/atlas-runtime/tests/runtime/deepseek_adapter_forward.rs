#![allow(
    dead_code,
    reason = "shared support files are included whole; this target uses a subset"
)]

#[allow(
    dead_code,
    reason = "this target uses a small part of the shared oracle"
)]
use atlas_oracle as oracle;
use atlas_testkit::deepseek_adapter_fixture as adapter_fixture;
use atlas_testkit::latent_fixture as fixture;

use std::collections::BTreeMap;

use atlas_backend::{NumericalExecutionOperation, NumericalPrimitive};
use atlas_backend_cpu::{ReferenceDeviceMemory, ReferenceOperation};
use atlas_core::{
    DynamicBlockFp8Ue8m0Policy, ExecutionContext, ExecutionTraceId, OperationKind, OutputRounding,
    QuantizedInputPolicy, TokenId, TokenPosition,
};
use atlas_runtime::{
    ActivationStoreCapacity, DeviceStoreCapacity, HostStoreCapacity, Runtime, RuntimeDeviceCapacity,
};
use fixture::{f32_values, ok, same_bits};
use oracle::config::NumericsMode;
use oracle::model::{ForwardOptions, forward};

const SEED: u64 = 0x5eed_adab;

fn context(token: u64) -> ExecutionContext {
    ExecutionContext::new(
        ExecutionTraceId::new(6280),
        TokenId::new(token),
        TokenPosition::new(0),
    )
}

#[test]
fn the_adapter_plan_has_the_position_zero_operation_count_for_the_tiny_checkpoint() {
    let t = adapter_fixture::adapter_tiny(SEED);
    let index = t.index();
    let plan = t.plan(&index);
    assert_eq!(plan.operations().len(), 1 + t.args.n_layers * 7 + 3);
    assert!(matches!(
        plan.operations().last().map(|o| o.kind()),
        Some(OperationKind::LanguageModelHead)
    ));
}

#[test]
fn adapter_forward_is_bit_exact_with_the_oracle_for_every_token() {
    let t = adapter_fixture::adapter_tiny(SEED);
    let mut selected_tokens = std::collections::BTreeSet::new();
    for token in 0..t.args.vocab_size as u64 {
        let index = t.index();
        let plan = t.plan(&index);
        let mut runtime = ok(Runtime::new(
            plan,
            index,
            HostStoreCapacity::new(1 << 26),
            ok(RuntimeDeviceCapacity::new(
                DeviceStoreCapacity::new(1 << 26),
                ActivationStoreCapacity::new(1 << 20),
            )),
            ReferenceDeviceMemory::with_reported_capacity(1 << 28),
        ));
        let outcome = ok(runtime.execute_single_token_forward(context(token)));
        let activation = match runtime.activation_store().activation(outcome.logits()) {
            Some(value) => value,
            None => panic!("the logits activation is not resident"),
        };
        let span = activation.span();
        let logits = f32_values(&ok(runtime.device_memory().read_allocation_bytes(
            activation.allocations()[span.allocation_index()].allocation(),
            span.offset(),
            span.length(),
        )));
        let expected = ok(forward(
            &t.oracle,
            &t.args,
            &ForwardOptions {
                token: token as u32,
                position: 0,
                layers: t.args.n_layers,
                numerics: NumericsMode::F32,
                pin_routing: BTreeMap::new(),
            },
        ));
        assert!(logits.iter().all(|v| v.is_finite()), "token {token}");
        assert!(logits.iter().any(|v| *v != 0.0), "token {token}");
        same_bits(&logits, &expected.logits, &format!("token {token} logits"));
        assert_eq!(
            outcome.selected_token().value(),
            u64::from(expected.selected_token),
            "token {token} selected token"
        );
        selected_tokens.insert(expected.selected_token);
    }
    // The comparison is only meaningful if the checkpoint does not collapse
    // every input to one output.
    assert!(
        selected_tokens.len() > 1,
        "every token selects {selected_tokens:?}"
    );
}

fn qat_policy() -> QuantizedInputPolicy {
    QuantizedInputPolicy::DynamicBlockFp8Ue8m0(ok(DynamicBlockFp8Ue8m0Policy::new(
        128,
        64,
        OutputRounding::Bf16,
    )))
}

fn run_token(
    t: &adapter_fixture::AdapterTiny,
    token: u64,
    policy: Option<QuantizedInputPolicy>,
) -> (Vec<f32>, u64) {
    let index = t.index();
    let mut plan = t.plan(&index);
    if let Some(policy) = policy {
        plan = plan.with_quantized_input_policy(policy);
    }
    let mut runtime = ok(Runtime::new(
        plan,
        index,
        HostStoreCapacity::new(1 << 26),
        ok(RuntimeDeviceCapacity::new(
            DeviceStoreCapacity::new(1 << 26),
            ActivationStoreCapacity::new(1 << 20),
        )),
        ReferenceDeviceMemory::with_reported_capacity(1 << 28),
    ));
    let outcome = ok(runtime.execute_single_token_forward(context(token)));
    let activation = match runtime.activation_store().activation(outcome.logits()) {
        Some(value) => value,
        None => panic!("the logits activation is not resident"),
    };
    let span = activation.span();
    let logits = f32_values(&ok(runtime.device_memory().read_allocation_bytes(
        activation.allocations()[span.allocation_index()].allocation(),
        span.offset(),
        span.length(),
    )));
    (logits, outcome.selected_token().value())
}

fn oracle_forward(
    t: &adapter_fixture::AdapterTiny,
    token: u64,
    numerics: NumericsMode,
) -> oracle::model::ForwardOutput {
    ok(forward(
        &t.oracle,
        &t.args,
        &ForwardOptions {
            token: token as u32,
            position: 0,
            layers: t.args.n_layers,
            numerics,
            pin_routing: BTreeMap::new(),
        },
    ))
}

#[test]
fn qat_adapter_forward_is_bit_exact_with_the_upstream_qat_oracle_for_every_token() {
    let t = adapter_fixture::adapter_tiny(SEED);
    let mut selected_tokens = std::collections::BTreeSet::new();
    let mut differs_from_f32 = 0;
    for token in 0..t.args.vocab_size as u64 {
        let (logits, selected) = run_token(&t, token, Some(qat_policy()));
        let expected = oracle_forward(&t, token, NumericsMode::UpstreamQat);
        assert!(logits.iter().all(|v| v.is_finite()), "token {token}");
        same_bits(
            &logits,
            &expected.logits,
            &format!("token {token} QAT logits"),
        );
        assert_eq!(
            selected,
            u64::from(expected.selected_token),
            "token {token} selected token"
        );
        selected_tokens.insert(expected.selected_token);
        // The policy must matter: the QAT logits are not the F32 logits.
        let f32_logits = oracle_forward(&t, token, NumericsMode::F32).logits;
        if f32_logits
            .iter()
            .zip(&logits)
            .any(|(a, b)| a.to_bits() != b.to_bits())
        {
            differs_from_f32 += 1;
        }
    }
    assert!(
        selected_tokens.len() > 1,
        "every token selects {selected_tokens:?}"
    );
    assert_eq!(
        differs_from_f32, t.args.vocab_size,
        "every token's QAT logits must differ from the F32 logits"
    );
}

#[test]
fn qat_routing_follows_the_oracle_on_every_layer_when_pinned_to_its_selection() {
    // Pinning the oracle to the F32 run's routing and comparing logits would hide a
    // routing difference; instead the QAT oracle is pinned to nothing and the
    // runtime's selected token and logits already agree above. This test pins the
    // oracle to its own QAT routing and requires the same logits: pinning changes
    // nothing when the runtime routes exactly like the oracle.
    let t = adapter_fixture::adapter_tiny(SEED);
    for token in [0_u64, 5, 11] {
        let free = oracle_forward(&t, token, NumericsMode::UpstreamQat);
        let pins: BTreeMap<usize, Vec<usize>> = (0..t.args.n_layers)
            .filter_map(|layer| free.routing_ids(layer).map(|ids| (layer, ids.to_vec())))
            .collect();
        let pinned = ok(forward(
            &t.oracle,
            &t.args,
            &ForwardOptions {
                token: token as u32,
                position: 0,
                layers: t.args.n_layers,
                numerics: NumericsMode::UpstreamQat,
                pin_routing: pins,
            },
        ));
        let (logits, _) = run_token(&t, token, Some(qat_policy()));
        same_bits(&logits, &pinned.logits, &format!("token {token} pinned"));
    }
}

/// Under the BF16 rounding policy the silu, multiply and routing-weight stages are still one
/// launch, and its result is the value that is rounded: a rounding launch follows every fused
/// launch directly, and no unfused silu or multiply is left.
#[test]
fn qat_experts_round_the_fused_gated_product_and_launch_no_unfused_silu_or_multiply() {
    let t = adapter_fixture::adapter_tiny(SEED);
    let index = t.index();
    let plan = t.plan(&index).with_quantized_input_policy(qat_policy());
    let mut runtime = ok(Runtime::new(
        plan,
        index,
        HostStoreCapacity::new(1 << 26),
        ok(RuntimeDeviceCapacity::new(
            DeviceStoreCapacity::new(1 << 26),
            ActivationStoreCapacity::new(1 << 20),
        )),
        ReferenceDeviceMemory::with_reported_capacity(1 << 28),
    ));
    let probe = runtime.device_memory().probe();
    ok(runtime.execute_single_token_forward(context(0)));
    let sequence: Vec<NumericalPrimitive> = ok(probe.timeline())
        .iter()
        .filter_map(|event| match event.operation() {
            ReferenceOperation::Numerical {
                primitive,
                operation: NumericalExecutionOperation::Execute,
            } => Some(primitive),
            _ => None,
        })
        .collect();
    assert!(!sequence.contains(&NumericalPrimitive::Silu));
    assert!(!sequence.contains(&NumericalPrimitive::Multiply));
    let fused: Vec<usize> = (0..sequence.len())
        .filter(|i| sequence[*i] == NumericalPrimitive::GatedProduct)
        .collect();
    assert!(
        !fused.is_empty(),
        "the tiny checkpoint routes through experts"
    );
    for i in fused {
        assert_eq!(
            sequence.get(i + 1),
            Some(&NumericalPrimitive::Bf16Rounding),
            "fused launch {i}"
        );
    }
}

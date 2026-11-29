#![allow(
    dead_code,
    reason = "shared support files are included whole; this target uses a subset"
)]

#[path = "support/deepseek_adapter_fixture.rs"]
mod adapter_fixture;
#[path = "support/latent_fixture.rs"]
mod fixture;
#[allow(
    dead_code,
    reason = "this target uses a small part of the shared oracle"
)]
#[path = "support/deepseek_v4_oracle/mod.rs"]
mod oracle;

use std::collections::BTreeMap;

use atlas_backends::ReferenceDeviceMemory;
use atlas_core::{ExecutionContext, ExecutionTraceId, OperationKind, TokenId, TokenPosition};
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

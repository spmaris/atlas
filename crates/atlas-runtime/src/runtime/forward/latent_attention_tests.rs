use super::*;
use crate::{
    ActivationStoreCapacity, DeviceStoreCapacity, HostStoreCapacity, RuntimeDeviceCapacity,
};
use atlas_backend::{DeviceMemoryOperation, NumericalPrimitive as Primitive};
use atlas_backend_cpu::{
    DeviceMemoryOutcome, ReferenceDeviceMemory, ReferenceFaultPlan, ReleaseKind,
};
use atlas_core::{ExecutionTraceId, TokenPosition};
use std::collections::BTreeSet;

use crate::{fixture, oracle};
use fixture::{embedding_row, floats_of, ok, tiny};
use oracle::config::NumericsMode;
use oracle::model::attention_stages;
use oracle::ops::{self, HcParams};

const SEED: u64 = 0x5eed_1a7e;
const TOKEN: u64 = 5;
const PUBLICATIONS: u64 = 20;

fn context(position: u64) -> ExecutionContext {
    ExecutionContext::new(
        ExecutionTraceId::new(6252),
        TokenId::new(TOKEN),
        TokenPosition::new(position),
    )
}

fn runtime(
    layer: usize,
    hyper_connection: bool,
    faults: ReferenceFaultPlan,
) -> (fixture::Tiny, Runtime<ReferenceDeviceMemory>) {
    let t = tiny(SEED);
    let index = t.index();
    let plan = fixture::forward_model(&index, &t.args, layer, hyper_connection);
    let runtime = ok(Runtime::new(
        plan,
        index,
        HostStoreCapacity::new(1 << 22),
        ok(RuntimeDeviceCapacity::new(
            DeviceStoreCapacity::new(1 << 22),
            ActivationStoreCapacity::new(1 << 16),
        )),
        ReferenceDeviceMemory::with_reported_capacity_and_fault_plan(1 << 24, faults),
    ));
    (t, runtime)
}

fn expected_logits(t: &fixture::Tiny, layer: usize) -> Vec<f32> {
    let (args, ck) = (&t.args, &t.oracle);
    let mode = NumericsMode::F32;
    let embedding = embedding_row(ck, args, TOKEN as usize);
    let streams: Vec<f32> = (0..args.hc_mult)
        .flat_map(|_| embedding.iter().copied())
        .collect();
    let hc = HcParams {
        hc: args.hc_mult,
        dim: args.dim,
        sinkhorn_iters: args.hc_sinkhorn_iters,
        norm_eps: args.norm_eps,
        eps: args.hc_eps,
    };
    let floats = |name: &str| floats_of(ck, name);
    let (mixed, coefficients) = ok(ops::hc_pre(
        &streams,
        &floats(&format!("layers.{layer}.hc_attn_fn")),
        &floats(&format!("layers.{layer}.hc_attn_scale")),
        &floats(&format!("layers.{layer}.hc_attn_base")),
        &hc,
        mode,
    ));
    let normed = ops::rms_norm(
        &mixed,
        &floats(&format!("layers.{layer}.attn_norm.weight")),
        args.norm_eps,
        mode,
    );
    let sublayer = ok(attention_stages(ck, args, layer, &normed, mode)).attn_out;
    let combined = ops::hc_post(
        &sublayer,
        &streams,
        &coefficients.post,
        &coefficients.comb,
        args.hc_mult,
        mode,
    );
    let collapsed = ok(ops::hc_head(
        &combined,
        &floats("hc_head_fn"),
        &floats("hc_head_scale"),
        &floats("hc_head_base"),
        &hc,
        mode,
    ));
    let last = ops::rms_norm(&collapsed, &floats("norm.weight"), args.norm_eps, mode);
    let head = floats("head.weight");
    (0..args.vocab_size)
        .map(|row| ops::dot_blocked(&head[row * args.dim..(row + 1) * args.dim], &last))
        .collect()
}

fn read_logits(
    r: &Runtime<ReferenceDeviceMemory>,
    outcome: &ForwardOutcome,
    width: usize,
) -> Vec<f32> {
    let a = match r.activation_store().activation(outcome.logits()) {
        Some(v) => v,
        None => panic!("the logits activation is not resident"),
    };
    fixture::f32_values(&ok(r.device_memory().read_allocation_bytes(
        a.allocations()[a.span().allocation_index()].allocation(),
        a.span().offset(),
        a.span().length(),
    )))
    .into_iter()
    .take(width)
    .collect()
}

#[test]
fn the_forward_matches_the_oracle_composition_for_every_attention_kind() {
    for layer in [0, 1, 2] {
        let (t, mut r) = runtime(layer, true, ReferenceFaultPlan::new());
        let outcome = ok(r.execute_single_token_forward(context(0)));
        assert_eq!(outcome.logits().value(), PUBLICATIONS, "layer {layer}");
        let logits = read_logits(&r, &outcome, t.args.vocab_size);
        let expected = expected_logits(&t, layer);
        let mut worst = 0.0_f32;
        for (index, (a, e)) in logits.iter().zip(&expected).enumerate() {
            let error = (a - e).abs();
            worst = worst.max(error);
            assert!(
                error <= 1e-5 * (1.0 + e.abs()),
                "layer {layer} logit {index}: {a} vs {e}"
            );
        }
        println!("layer {layer}: max logit error {worst:e}");
        assert!(!logits.iter().all(|v| *v == 0.0));
        assert_eq!(
            r.activation_store().resident_bytes(),
            t.args.vocab_size as u64 * 4
        );
        assert_eq!(r.activation_store().reserved_bytes(), 0);
        assert_eq!(r.activation_store().quarantined_bytes(), 0);
        assert!(!outcome.summary().failed);
    }
}

fn publication_counts() -> Vec<u64> {
    vec![1; PUBLICATIONS as usize]
}

#[test]
fn every_publication_commit_failure_leaves_no_output_or_leak() {
    let counts = publication_counts();
    for successful_commits in 0..PUBLICATIONS {
        let (_t, mut r) = runtime(1, true, ReferenceFaultPlan::new());
        let probe = r.device_memory().probe();
        r.activation_store
            .fail_commit_after_for_test(successful_commits);
        let error = match r.execute_single_token_forward(context(0)) {
            Err(e) => e,
            Ok(_) => panic!("commit {successful_commits} must fail"),
        };
        assert!(
            matches!(
                &error,
                RuntimeError::ActivationStore {
                    activation,
                    source: ActivationStoreError::AccountingOverflow,
                } if activation.value() == successful_commits + 1
            ),
            "commit {successful_commits}: {error:?}"
        );
        assert_eq!(r.activation_store().resident_bytes(), 0);
        assert_eq!(r.activation_store().reserved_bytes(), 0);
        assert_eq!(r.activation_store().quarantined_bytes(), 0);
        let events = ok(probe.events());
        let releases: Vec<_> = events
            .iter()
            .filter(|e| e.operation() == DeviceMemoryOperation::Release)
            .collect();
        assert_eq!(
            releases.len() as u64,
            counts[..=successful_commits as usize].iter().sum::<u64>(),
            "commit {successful_commits}: one release per allocated activation"
        );
        assert!(
            releases
                .iter()
                .all(|e| e.release_kind() == Some(ReleaseKind::Explicit)
                    && e.outcome() == DeviceMemoryOutcome::Completed)
        );
        let unique: BTreeSet<_> = releases.iter().filter_map(|e| e.allocation()).collect();
        assert_eq!(unique.len(), releases.len(), "no allocation released twice");
    }
}

fn release_failures(error: &RuntimeError, found: &mut Vec<u64>) {
    match error {
        RuntimeError::ActivationRelease {
            source: atlas_backend::BackendError::ReferenceMemoryFault { call, .. },
            ..
        } => found.push(*call),
        RuntimeError::ForwardCleanup { primary, secondary }
        | RuntimeError::AttentionCleanup { primary, secondary } => {
            release_failures(primary, found);
            release_failures(secondary, found);
        }
        RuntimeError::ActivationCleanup {
            primary, release, ..
        } => {
            release_failures(primary, found);
            if let Some(atlas_backend::BackendError::ReferenceMemoryFault { call, .. }) =
                release.as_deref()
            {
                found.push(*call);
            }
        }
        _ => {}
    }
}

#[test]
fn every_release_failure_is_reported_once_and_quarantines_exactly_those_bytes() {
    let (_t, mut baseline) = runtime(1, true, ReferenceFaultPlan::new());
    let probe = baseline.device_memory().probe();
    ok(baseline.execute_single_token_forward(context(0)));
    let releases: Vec<_> = ok(probe.events())
        .into_iter()
        .filter(|e| e.operation() == DeviceMemoryOperation::Release)
        .collect();
    assert_eq!(releases.len() as u64, PUBLICATIONS - 1);
    for call in 1..=releases.len() as u64 {
        let expected = &releases[call as usize - 1];
        let (_t, mut r) = runtime(
            1,
            true,
            ReferenceFaultPlan::new().fail_release_on_call(call),
        );
        let probe = r.device_memory().probe();
        let error = match r.execute_single_token_forward(context(0)) {
            Err(e) => e,
            Ok(_) => panic!("release {call} must fail"),
        };
        let mut found = Vec::new();
        release_failures(&error, &mut found);
        assert_eq!(
            found,
            vec![call],
            "release {call}: exactly the injected failure, none fabricated or dropped: {error:?}"
        );
        assert_eq!(r.activation_store().resident_bytes(), 0, "release {call}");
        assert_eq!(r.activation_store().reserved_bytes(), 0, "release {call}");
        assert_eq!(
            r.activation_store().quarantined_bytes(),
            expected.byte_len(),
            "release {call}"
        );
        let explicit: Vec<_> = ok(probe.events())
            .into_iter()
            .filter(|e| {
                e.operation() == DeviceMemoryOperation::Release
                    && e.release_kind() != Some(ReleaseKind::DropFallback)
            })
            .collect();
        let unique: BTreeSet<_> = explicit.iter().filter_map(|e| e.allocation()).collect();
        assert_eq!(unique.len(), explicit.len(), "one explicit release each");
    }
}

#[test]
fn every_new_backend_call_failure_inside_the_forward_leaves_nothing_behind() {
    use atlas_backend::NumericalExecutionOperation as Stage;
    for (primitive, executes) in [
        (Primitive::BlockScaledFp8Linear, 6),
        (Primitive::UnweightedRmsNormalization, 1),
        (Primitive::TailRotary, 3),
        (Primitive::SinkAttention, 1),
    ] {
        for call in 1..=executes {
            let (_t, mut r) = runtime(
                1,
                true,
                ReferenceFaultPlan::new().fail_numerical_on_call(primitive, call),
            );
            let error = match r.execute_single_token_forward(context(0)) {
                Err(e) => e,
                Ok(_) => panic!("{primitive:?} Execute {call} must fail"),
            };
            assert!(
                matches!(
                    &error,
                    RuntimeError::AttentionBackend {
                        phase: Stage::Execute,
                        source: atlas_backend::BackendError::ReferenceNumericalFault {
                            primitive: p,
                            call: c,
                            ..
                        },
                        ..
                    } if *p == primitive && *c == call
                ),
                "{primitive:?} Execute {call}: {error:?}"
            );
            assert_eq!(r.activation_store().resident_bytes(), 0);
            assert_eq!(r.activation_store().reserved_bytes(), 0);
            assert_eq!(r.activation_store().quarantined_bytes(), 0);
        }
    }
    // Every wait of the forward fails once. Waits made by the fixture itself
    // are skipped: the fault is armed for the run's own waits.
    let (before, total) = {
        let (_t, mut clean) = runtime(1, true, ReferenceFaultPlan::new());
        let before =
            crate::runtime::tests::count_waits(&ok(clean.device_memory().probe().timeline()));
        ok(clean.execute_single_token_forward(context(0)));
        let total =
            crate::runtime::tests::count_waits(&ok(clean.device_memory().probe().timeline()));
        (before, total)
    };
    assert!(total > before, "the forward made no waits");
    let mut attention_waits = 0;
    for k in before + 1..=total {
        let (_t, mut r) = runtime(1, true, ReferenceFaultPlan::new().fail_wait_on_call(k));
        let error = match r.execute_single_token_forward(context(0)) {
            Err(e) => e,
            Ok(_) => panic!("wait {k} must fail"),
        };
        if matches!(
            &error,
            RuntimeError::AttentionBackend {
                phase: Stage::Synchronize,
                source: atlas_backend::BackendError::ReferenceMemoryFault {
                    operation: atlas_backend::DeviceMemoryOperation::Synchronize,
                    call,
                },
                ..
            } if *call == k
        ) {
            attention_waits += 1;
        }
        assert_eq!(r.activation_store().resident_bytes(), 0, "wait {k}");
        assert_eq!(r.activation_store().reserved_bytes(), 0, "wait {k}");
        assert_eq!(r.activation_store().quarantined_bytes(), 0, "wait {k}");
    }
    assert!(attention_waits >= 10, "{attention_waits}");
}

#[test]
fn a_single_stream_plan_refuses_a_sublayer_without_a_residual() {
    let (_t, mut r) = runtime(0, false, ReferenceFaultPlan::new());
    let error = match r.execute_single_token_forward(context(0)) {
        Err(e) => e,
        Ok(_) => panic!("a latent-sink attention needs the stream operations"),
    };
    assert!(
        matches!(
            error,
            RuntimeError::SublayerRequiresHyperConnection { operation: 1 }
        ),
        "{error:?}"
    );
    assert_eq!(r.activation_store().resident_bytes(), 0);
    assert_eq!(r.activation_store().reserved_bytes(), 0);
    assert!(
        r.device_store().group(WeightGroupId::new(1)).is_none(),
        "the attention group was never staged"
    );
}

#[test]
fn position_above_zero_stops_the_forward_before_the_attention_stages_anything() {
    let (_t, mut r) = runtime(1, true, ReferenceFaultPlan::new());
    let error = match r.execute_single_token_forward(context(1)) {
        Err(e) => e,
        Ok(_) => panic!("position 1 needs sequence state"),
    };
    assert!(
        matches!(
            error,
            RuntimeError::PositionRequiresSequenceState {
                operation: 2,
                position: 1
            }
        ),
        "{error:?}"
    );
    assert_eq!(r.activation_store().resident_bytes(), 0);
    assert_eq!(r.activation_store().reserved_bytes(), 0);
    assert_eq!(r.activation_store().quarantined_bytes(), 0);
    assert!(
        r.device_store().group(WeightGroupId::new(1)).is_none(),
        "the attention weights were never staged"
    );
}

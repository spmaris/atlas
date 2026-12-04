use super::*;
use crate::{
    ActivationStoreCapacity, DeviceStoreCapacity, HostStoreCapacity, RuntimeDeviceCapacity,
};
use atlas_backend::{
    DeviceMemoryOperation, NumericalExecutionOperation as Stage, NumericalPrimitive as Primitive,
};
use atlas_backend_cpu::{
    DeviceMemoryOutcome, ReferenceDeviceMemory, ReferenceFaultPlan, ReferenceOperation, ReleaseKind,
};
use atlas_core::{
    DynamicBlockFp8Ue8m0Policy, ExecutionTraceId, OutputRounding, QuantizedInputPolicy,
    TokenPosition,
};
use std::collections::{BTreeMap, BTreeSet};

use crate::adapter_fixture::{AdapterTiny, adapter_tiny};
use crate::fixture::ok;

const SEED: u64 = 0x5eed_adab;
const TOKEN: u64 = 5;

fn context() -> ExecutionContext {
    ExecutionContext::new(
        ExecutionTraceId::new(6290),
        TokenId::new(TOKEN),
        TokenPosition::new(0),
    )
}

fn policy(block: u32, kv_block: u32, rounding: OutputRounding) -> QuantizedInputPolicy {
    QuantizedInputPolicy::DynamicBlockFp8Ue8m0(ok(DynamicBlockFp8Ue8m0Policy::new(
        block, kv_block, rounding,
    )))
}

fn qat() -> QuantizedInputPolicy {
    policy(128, 64, OutputRounding::Bf16)
}

fn build(
    t: &AdapterTiny,
    declared: Option<QuantizedInputPolicy>,
    faults: ReferenceFaultPlan,
) -> Result<Runtime<ReferenceDeviceMemory>, RuntimeError> {
    let index = t.index();
    let mut plan = t.plan(&index);
    if let Some(declared) = declared {
        plan = plan.with_quantized_input_policy(declared);
    }
    Runtime::new(
        plan,
        index,
        HostStoreCapacity::new(1 << 26),
        ok(RuntimeDeviceCapacity::new(
            DeviceStoreCapacity::new(1 << 26),
            ActivationStoreCapacity::new(1 << 20),
        )),
        ReferenceDeviceMemory::with_reported_capacity_and_fault_plan(1 << 28, faults),
    )
}

fn runtime(
    declared: Option<QuantizedInputPolicy>,
    faults: ReferenceFaultPlan,
) -> (AdapterTiny, Runtime<ReferenceDeviceMemory>) {
    let t = adapter_tiny(SEED);
    let r = ok(build(&t, declared, faults));
    (t, r)
}

fn completed_calls(r: &Runtime<ReferenceDeviceMemory>) -> BTreeMap<String, u64> {
    let mut counts = BTreeMap::new();
    for event in ok(r.device_memory().probe().timeline()) {
        if let ReferenceOperation::Numerical {
            primitive,
            operation: Stage::Execute,
        } = event.operation()
            && event.outcome() == DeviceMemoryOutcome::Completed
        {
            *counts.entry(format!("{primitive:?}")).or_insert(0) += 1;
        }
    }
    counts
}

fn backend_fault(error: &RuntimeError) -> Option<(Stage, &atlas_backend::BackendError)> {
    match error {
        RuntimeError::AttentionBackend { phase, source, .. }
        | RuntimeError::StreamBackend { phase, source, .. }
        | RuntimeError::ExpertBackend { phase, source, .. }
        | RuntimeError::NormalizationBackend { phase, source, .. } => Some((*phase, source)),
        _ => None,
    }
}

fn numerical_fault(error: &RuntimeError) -> Option<(Primitive, Stage, u64)> {
    match backend_fault(error) {
        Some((
            phase,
            atlas_backend::BackendError::ReferenceNumericalFault {
                primitive, call, ..
            },
        )) => Some((*primitive, phase, *call)),
        _ => None,
    }
}

fn wait_fault(error: &RuntimeError) -> Option<(Stage, u64)> {
    match backend_fault(error) {
        Some((
            phase,
            atlas_backend::BackendError::ReferenceMemoryFault {
                operation: DeviceMemoryOperation::Synchronize,
                call,
            },
        )) => Some((phase, *call)),
        _ => None,
    }
}

fn assert_nothing_left(r: &Runtime<ReferenceDeviceMemory>, context: &str) {
    assert_eq!(r.activation_store().resident_bytes(), 0, "{context}");
    assert_eq!(r.activation_store().reserved_bytes(), 0, "{context}");
    assert_eq!(r.activation_store().quarantined_bytes(), 0, "{context}");
}

#[test]
fn the_qat_forward_runs_the_quantization_primitives_with_pinned_call_counts() {
    let (t, mut r) = runtime(Some(qat()), ReferenceFaultPlan::new());
    let outcome = ok(r.execute_single_token_forward(context()));
    let calls = completed_calls(&r);
    let layers = t.args.n_layers as u64;
    assert_eq!(calls.get("ActivationQuantization"), Some(&(layers * 10)));
    assert_eq!(calls.get("KvFakeQuantization"), Some(&layers));
    assert_eq!(calls.get("Bf16Rounding"), Some(&(layers * 29 + 2)));
    assert_eq!(
        r.activation_store().resident_bytes(),
        t.args.vocab_size as u64 * 4
    );
    assert_eq!(r.activation_store().reserved_bytes(), 0);
    assert_eq!(r.activation_store().quarantined_bytes(), 0);
    assert!(!outcome.summary().failed);
    let (_t, mut plain) = runtime(None, ReferenceFaultPlan::new());
    let plain_outcome = ok(plain.execute_single_token_forward(context()));
    let plain_calls = completed_calls(&plain);
    assert_eq!(plain_calls.get("ActivationQuantization"), None);
    assert_eq!(plain_calls.get("Bf16Rounding"), None);
    assert_eq!(plain_calls.get("KvFakeQuantization"), None);
    assert!(
        outcome.logits().value() > plain_outcome.logits().value(),
        "the QAT forward publishes the quantized activations as well"
    );
}

#[test]
fn output_rounding_none_quantizes_activations_but_never_rounds() {
    let t = adapter_tiny(SEED);
    let mut r = ok(build(
        &t,
        Some(policy(128, 64, OutputRounding::None)),
        ReferenceFaultPlan::new(),
    ));
    ok(r.execute_single_token_forward(context()));
    let calls = completed_calls(&r);
    assert_eq!(calls.get("Bf16Rounding"), None);
    assert_eq!(
        calls.get("ActivationQuantization"),
        Some(&(t.args.n_layers as u64 * 10))
    );
    assert_eq!(
        calls.get("KvFakeQuantization"),
        Some(&(t.args.n_layers as u64))
    );
}

#[test]
fn the_runtime_refuses_policies_it_cannot_execute_before_any_staging() {
    let t = adapter_tiny(SEED);
    for declared in [
        policy(64, 64, OutputRounding::Bf16),
        policy(256, 64, OutputRounding::Bf16),
        policy(128, 48, OutputRounding::Bf16),
        policy(128, 128, OutputRounding::Bf16),
    ] {
        match build(&t, Some(declared), ReferenceFaultPlan::new()) {
            Err(RuntimeError::UnsupportedQuantizedInputPolicy { policy: rejected }) => {
                assert_eq!(rejected, declared)
            }
            Err(other) => panic!("unexpected error for {declared:?}: {other:?}"),
            Ok(_) => panic!("the runtime accepted {declared:?}"),
        }
    }
    assert!(build(&t, Some(qat()), ReferenceFaultPlan::new()).is_ok());
}

fn publications() -> u64 {
    let (_t, mut r) = runtime(Some(qat()), ReferenceFaultPlan::new());
    ok(r.execute_single_token_forward(context()))
        .logits()
        .value()
}

#[test]
fn every_qat_publication_commit_failure_leaves_no_output_or_leak() {
    let total = publications();
    let (_t, mut plain) = runtime(None, ReferenceFaultPlan::new());
    let plain_total = ok(plain.execute_single_token_forward(context()))
        .logits()
        .value();
    assert!(
        total > plain_total,
        "the quantized activations are published too ({total} vs {plain_total})"
    );
    for successful_commits in 0..total {
        let (_t, mut r) = runtime(Some(qat()), ReferenceFaultPlan::new());
        let probe = r.device_memory().probe();
        r.activation_store
            .fail_commit_after_for_test(successful_commits);
        let error = match r.execute_single_token_forward(context()) {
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
        assert_nothing_left(&r, &format!("commit {successful_commits}"));
        let releases: Vec<_> = ok(probe.events())
            .into_iter()
            .filter(|e| e.operation() == DeviceMemoryOperation::Release)
            .collect();
        assert_eq!(
            releases.len() as u64,
            successful_commits + 1,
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
        | RuntimeError::AttentionCleanup { primary, secondary }
        | RuntimeError::ExpertCleanup { primary, secondary } => {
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
fn every_qat_release_failure_is_reported_once_and_quarantines_exactly_those_bytes() {
    let (_t, mut baseline) = runtime(Some(qat()), ReferenceFaultPlan::new());
    let probe = baseline.device_memory().probe();
    let total = ok(baseline.execute_single_token_forward(context()))
        .logits()
        .value();
    let releases: Vec<_> = ok(probe.events())
        .into_iter()
        .filter(|e| e.operation() == DeviceMemoryOperation::Release)
        .collect();
    assert_eq!(releases.len() as u64, total - 1);
    for call in 1..=releases.len() as u64 {
        let expected = &releases[call as usize - 1];
        let (_t, mut r) = runtime(
            Some(qat()),
            ReferenceFaultPlan::new().fail_release_on_call(call),
        );
        let probe = r.device_memory().probe();
        let error = match r.execute_single_token_forward(context()) {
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
fn every_qat_primitive_call_failure_is_typed_and_leaves_nothing_behind() {
    let (_t, mut baseline) = runtime(Some(qat()), ReferenceFaultPlan::new());
    ok(baseline.execute_single_token_forward(context()));
    let timeline = ok(baseline.device_memory().probe().timeline());
    let executes = completed_calls(&baseline);
    let mut enumerated = 0;
    for (primitive, name) in [
        (Primitive::ActivationQuantization, "ActivationQuantization"),
        (Primitive::KvFakeQuantization, "KvFakeQuantization"),
        (Primitive::Bf16Rounding, "Bf16Rounding"),
    ] {
        let count = executes.get(name).copied().unwrap_or(0);
        assert!(count > 0, "{name} is never called");
        for phase in [Stage::Execute, Stage::Synchronize] {
            for call in 1..=count {
                let wait = crate::runtime::tests::wait_after_launch(&timeline, primitive, call);
                let faults = if phase == Stage::Execute {
                    ReferenceFaultPlan::new().fail_numerical_on_call(primitive, call)
                } else {
                    ReferenceFaultPlan::new().fail_wait_on_call(wait)
                };
                let (_t, mut r) = runtime(Some(qat()), faults);
                let error = match r.execute_single_token_forward(context()) {
                    Err(e) => e,
                    Ok(_) => panic!("{name} {phase:?} {call} must fail"),
                };
                if phase == Stage::Execute {
                    assert_eq!(
                        numerical_fault(&error),
                        Some((primitive, phase, call)),
                        "{name} {phase:?} {call}: {error:?}"
                    );
                } else {
                    assert_eq!(
                        wait_fault(&error),
                        Some((phase, wait)),
                        "{name} {phase:?} {call}: {error:?}"
                    );
                }
                assert_nothing_left(&r, &format!("{name} {phase:?} {call}"));
                enumerated += 1;
            }
        }
    }
    assert!(enumerated > 100, "enumerated only {enumerated} calls");
}

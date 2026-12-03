use super::*;
use crate::*;
use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_core::*;
use {atlas_backend::*, atlas_backend_cpu::*};
#[allow(dead_code, reason = "the shared support file is included whole")]
mod fixtures {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/runtime/support/attention.rs"
    ));
}
use fixtures::*;

type Rt = Runtime<ReferenceDeviceMemory>;
const ACTIVATIONS: u64 = 160;
const KV_BYTES: u64 = 512;
const ROWS: u64 = 3;

fn setup_rows(
    faults: ReferenceFaultPlan,
    rows: u64,
) -> (tempfile::TempDir, Rt, ActivationId, KvCacheId) {
    let backend = ReferenceDeviceMemory::with_reported_capacity_and_fault_plan(
        288 + ACTIVATIONS + KV_BYTES,
        faults,
    );
    let (dir, mut r) = fixture_with_kv_bytes(ACTIVATIONS, KV_BYTES, backend, StoredDType::F32);
    let input = prepare(&mut r);
    let kv = ok(r.create_kv_cache(geometry(0, KvCacheRole::KeyAndValuePlanes, rows, 2, 2)));
    (dir, r, input, kv)
}

fn setup(faults: ReferenceFaultPlan) -> (tempfile::TempDir, Rt, ActivationId, KvCacheId) {
    setup_rows(faults, ROWS)
}

fn geometry(layer: u32, role: KvCacheRole, rows: u64, heads: u64, dim: u64) -> KvCacheGeometry {
    KvCacheGeometry::new(layer, role, rows, heads, dim, StoredDType::F32)
}

fn step(
    r: &mut Rt,
    input: ActivationId,
    position: u64,
    kv: KvCacheId,
) -> Result<ActivationId, RuntimeError> {
    let action = SchedulerAction::Execute {
        operation_index: 1,
        input: OperationInput::ActivationWithKvCache {
            execution: context(position),
            activation: input,
            kv_cache: kv,
        },
    };
    match r.execute_attention_scheduler_action(action) {
        Ok(SchedulerActionOutcome::Executed { activation, .. }) => Ok(activation),
        Ok(other) => panic!("unexpected outcome {other:?}"),
        Err(error) => Err(error),
    }
}

fn floats(r: &Rt, id: ActivationId) -> Vec<f32> {
    read(r, id)
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn assert_close(actual: &[f32], expected: &[f32], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}");
    for (a, e) in actual.iter().zip(expected) {
        // NaN fails: the comparison is written so that only a true "<=" passes.
        assert!(
            (a - e).abs() <= 1e-5 * (1.0 + e.abs()),
            "{label}: {a} vs {e}"
        );
    }
}

fn rotate(row: [f32; 4], position: u64) -> [f32; 4] {
    let (sin, cos) = (position as f32).sin_cos();
    [
        row[0] * cos - row[1] * sin,
        row[0] * sin + row[1] * cos,
        row[2] * cos - row[3] * sin,
        row[2] * sin + row[3] * cos,
    ]
}

fn reference(tokens: usize) -> Vec<[f32; 4]> {
    let weights = [2.0_f32, 4., 6., 8.];
    let mut keys: Vec<[f32; 4]> = vec![];
    let mut values: Vec<[f32; 4]> = vec![];
    let mut outputs: Vec<[f32; 4]> = vec![];
    let mut x = [1.0_f32; 4];
    for position in 0..tokens {
        let mean = x.iter().map(|v| v * v).sum::<f32>() / 4.0;
        let scale = 1.0 / (mean + 3.0).sqrt();
        let norm: [f32; 4] = std::array::from_fn(|i| x[i] * scale * weights[i]);
        let q = rotate(norm, position as u64);
        keys.push(rotate(norm, position as u64));
        values.push(norm.map(|v| v * 2.0));
        let mut context = [0.0_f32; 4];
        for head in 0..2 {
            let scores: Vec<f32> = keys
                .iter()
                .map(|k| {
                    (q[head * 2] * k[head * 2] + q[head * 2 + 1] * k[head * 2 + 1]) / 2.0_f32.sqrt()
                })
                .collect();
            let max = scores.iter().copied().fold(scores[0], f32::max);
            let numerators: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
            let denominator: f32 = numerators.iter().sum();
            for c in 0..2 {
                context[head * 2 + c] = numerators
                    .iter()
                    .zip(&values)
                    .map(|(n, v)| n / denominator * v[head * 2 + c])
                    .sum();
            }
        }
        let out: [f32; 4] = std::array::from_fn(|i| x[i] + context[i]);
        outputs.push(out);
        x = out;
    }
    outputs
}

fn legacy(r: &mut Rt, input: ActivationId, position: u64) -> ActivationId {
    let action = SchedulerAction::Execute {
        operation_index: 1,
        input: OperationInput::Activation {
            execution: context(position),
            activation: input,
        },
    };
    match ok(r.execute_attention_scheduler_action(action)) {
        SchedulerActionOutcome::Executed { activation, .. } => activation,
        other => panic!("unexpected outcome {other:?}"),
    }
}

fn events(r: &Rt) -> usize {
    ok(r.device_memory.probe().timeline()).len()
}

fn committed(r: &Rt, kv: KvCacheId) -> u64 {
    r.kv_cache_store
        .cache(kv)
        .map_or(u64::MAX, |c| c.committed_rows())
}

fn assert_no_extension(r: &mut Rt, kv: KvCacheId) {
    assert!(matches!(
        r.kv_cache_store.extension_view_mut(kv),
        Err(KvCacheViewError::Store(
            KvCacheStoreError::MissingExtension { .. }
        ))
    ));
}

fn assert_refused_untouched(
    r: &mut Rt,
    input: ActivationId,
    kv: KvCacheId,
    position: u64,
    check: impl Fn(&KvAttentionError) -> bool,
) {
    let (timeline, resident, reserved) = (
        events(r),
        r.activation_store.resident_bytes(),
        r.activation_store.reserved_bytes(),
    );
    let (kv_resident, kv_reserved) = (
        r.kv_cache_store.resident_bytes(),
        r.kv_cache_store.reserved_bytes(),
    );
    let rows = committed(r, kv);
    match step(r, input, position, kv) {
        Err(RuntimeError::KvAttention(error)) => assert!(check(&error), "{error:?}"),
        other => panic!("expected a KV attention refusal, got {other:?}"),
    }
    assert_eq!(events(r), timeline, "no backend event");
    assert_eq!(r.activation_store.resident_bytes(), resident);
    assert_eq!(r.activation_store.reserved_bytes(), reserved);
    assert_eq!(r.kv_cache_store.resident_bytes(), kv_resident);
    assert_eq!(r.kv_cache_store.reserved_bytes(), kv_reserved);
    assert_eq!(committed(r, kv), rows);
    assert_no_extension(r, kv);
}

#[test]
fn multi_token_sequence_matches_the_independent_host_reference() {
    let (_d, mut r, mut input, kv) = setup(ReferenceFaultPlan::new());
    let expected = reference(3);
    let mut checked = 0;
    for (position, row) in expected.iter().enumerate() {
        let out = ok(step(&mut r, input, position as u64, kv));
        assert_close(&floats(&r, out), row, &format!("position {position}"));
        assert_eq!(committed(&r, kv), position as u64 + 1);
        assert_no_extension(&mut r, kv);
        if position > 0 {
            ok(r.evict_activation(input));
        }
        input = out;
        checked += 1;
    }
    assert_eq!(checked, 3);
}

#[test]
fn last_row_fits_and_the_next_token_is_refused_before_any_work() {
    let (_d, mut r, input, kv) = setup_rows(ReferenceFaultPlan::new(), 2);
    let first = ok(step(&mut r, input, 0, kv));
    let second = ok(step(&mut r, first, 1, kv));
    assert_close(&floats(&r, second), &reference(2)[1], "last row");
    assert_eq!(committed(&r, kv), 2);
    assert_refused_untouched(&mut r, second, kv, 2, |e| {
        matches!(e, KvAttentionError::CapacityExhausted { capacity: 2, .. })
    });
}

#[test]
fn position_zero_equals_the_legacy_output_and_later_positions_use_the_past() {
    let (_d, mut r, input, kv) = setup(ReferenceFaultPlan::new());
    let legacy0 = legacy(&mut r, input, 0);
    let cached0 = ok(step(&mut r, input, 0, kv));
    assert_eq!(read(&r, cached0), read(&r, legacy0));
    let (timeline, resident, reserved) = (
        events(&r),
        r.activation_store.resident_bytes(),
        r.activation_store.reserved_bytes(),
    );
    let action = SchedulerAction::Execute {
        operation_index: 1,
        input: OperationInput::Activation {
            execution: context(1),
            activation: cached0,
        },
    };
    match r.execute_attention_scheduler_action(action) {
        Err(RuntimeError::KvAttention(error)) => assert!(
            matches!(*error, KvAttentionError::CacheRequired { .. }),
            "{error:?}"
        ),
        other => panic!("expected CacheRequired, got {other:?}"),
    }
    assert_eq!(events(&r), timeline, "no backend event");
    assert_eq!(r.activation_store.resident_bytes(), resident);
    assert_eq!(r.activation_store.reserved_bytes(), reserved);
    assert_eq!(committed(&r, kv), 1);
    assert_no_extension(&mut r, kv);
    let cached1 = ok(step(&mut r, cached0, 1, kv));
    assert_close(&floats(&r, cached1), &reference(2)[1], "position 1");
    let other = ok(r.create_kv_cache(geometry(0, KvCacheRole::KeyAndValuePlanes, ROWS, 2, 2)));
    let _different_past = ok(step(&mut r, cached0, 0, other));
    let other1 = ok(step(&mut r, cached0, 1, other));
    assert_ne!(read(&r, other1), read(&r, cached1));
}

#[test]
fn every_refusal_happens_before_any_allocation_reservation_or_extension() {
    let (_d, mut r, input, kv) = setup(ReferenceFaultPlan::new());
    let other_layer =
        ok(r.create_kv_cache(geometry(1, KvCacheRole::KeyAndValuePlanes, ROWS, 2, 2)));
    let shared_row = ok(r.create_kv_cache(geometry(0, KvCacheRole::KeyValue, ROWS, 2, 2)));
    let reshaped = ok(r.create_kv_cache(geometry(0, KvCacheRole::KeyAndValuePlanes, 1, 1, 4)));
    let evicted = ok(r.create_kv_cache(geometry(0, KvCacheRole::KeyAndValuePlanes, 1, 2, 2)));
    ok(r.evict_kv_cache(evicted));
    assert_refused_untouched(&mut r, input, evicted, 0, |e| {
        matches!(e, KvAttentionError::UnknownCache { .. })
    });
    assert_refused_untouched(&mut r, input, other_layer, 0, |e| {
        matches!(
            e,
            KvAttentionError::LayerMismatch {
                operation_layer: 0,
                cache_layer: 1,
                ..
            }
        )
    });
    assert_refused_untouched(&mut r, input, shared_row, 0, |e| {
        matches!(
            e,
            KvAttentionError::RoleMismatch {
                role: KvCacheRole::KeyValue,
                ..
            }
        )
    });
    assert_refused_untouched(&mut r, input, reshaped, 0, |e| {
        matches!(
            e,
            KvAttentionError::ShapeMismatch {
                cache_heads: 1,
                cache_head_dim: 4,
                ..
            }
        )
    });
    for position in [1, 2, 9] {
        assert_refused_untouched(&mut r, input, kv, position, |e| {
            matches!(
                e,
                KvAttentionError::PositionMismatch {
                    committed_rows: 0,
                    ..
                }
            )
        });
    }
    ok(r.kv_cache_store.begin_extension(kv, 1));
    let before = events(&r);
    assert!(matches!(
        step(&mut r, input, 0, kv),
        Err(RuntimeError::KvAttention(error)) if matches!(*error, KvAttentionError::Extension { .. })
    ));
    assert_eq!(events(&r), before);
    ok(r.kv_cache_store.cancel_extension(kv));
    let out = ok(step(&mut r, input, 0, kv));
    assert_close(&floats(&r, out), &reference(1)[0], "after refusals");
}

fn assert_recovered(r: &mut Rt, input: ActivationId, kv: KvCacheId, baseline: u64, label: &str) {
    assert_eq!(committed(r, kv), 0, "{label}");
    assert_no_extension(r, kv);
    assert_eq!(r.activation_store.resident_bytes(), baseline, "{label}");
    assert_eq!(r.activation_store.reserved_bytes(), 0, "{label}");
    assert_eq!(r.kv_cache_store.reserved_bytes(), 0, "{label}");
    let out = ok(step(r, input, 0, kv));
    assert_close(&floats(r, out), &reference(1)[0], label);
    assert_eq!(committed(r, kv), 1, "{label}");
}

type Filter = fn(&ReferenceEvent) -> bool;

fn count(r: &Rt, filter: Filter) -> u64 {
    ok(r.device_memory.probe().timeline())
        .iter()
        .filter(|e| filter(e))
        .count() as u64
}

fn sweep(label: &str, fault: fn(u64) -> ReferenceFaultPlan, filter: Filter, quarantine: bool) {
    let (_d, mut clean, input, kv) = setup(ReferenceFaultPlan::new());
    let before = count(&clean, filter);
    ok(step(&mut clean, input, 0, kv));
    let calls = count(&clean, filter) - before;
    assert!(calls > 0, "{label}: the token made no such call");
    for n in before + 1..=before + calls {
        let (_d, mut r, input, kv) = setup(fault(n));
        let baseline = r.activation_store.resident_bytes();
        assert!(step(&mut r, input, 0, kv).is_err(), "{label} {n}");
        if !quarantine {
            assert_eq!(r.activation_store.quarantined_bytes(), 0, "{label} {n}");
        }
        assert_recovered(&mut r, input, kv, baseline, &format!("{label} {n}"));
    }
}

fn numerical(
    e: &ReferenceEvent,
    primitive: NumericalPrimitive,
    op: NumericalExecutionOperation,
) -> bool {
    e.operation()
        == ReferenceOperation::Numerical {
            primitive,
            operation: op,
        }
}

#[test]
fn allocation_failures_leave_the_cache_and_activations_untouched() {
    sweep(
        "allocate",
        |n| ReferenceFaultPlan::new().fail_allocate_on_call(n),
        |e| e.operation() == ReferenceOperation::Memory(DeviceMemoryOperation::Allocate),
        false,
    );
}

#[test]
fn release_failures_quarantine_but_leave_the_cache_untouched() {
    sweep(
        "release",
        |n| ReferenceFaultPlan::new().fail_release_on_call(n),
        |e| e.operation() == ReferenceOperation::Memory(DeviceMemoryOperation::Release),
        true,
    );
}

#[test]
fn execute_failures_of_every_primitive_leave_the_cache_untouched() {
    use NumericalExecutionOperation::Execute;
    use NumericalPrimitive::*;
    sweep(
        "prefix execute",
        |n| ReferenceFaultPlan::new().fail_numerical_on_call(PrefixAttention, Execute, n),
        |e| numerical(e, PrefixAttention, Execute),
        false,
    );
    sweep(
        "rotary execute",
        |n| ReferenceFaultPlan::new().fail_numerical_on_call(Rotary, Execute, n),
        |e| numerical(e, Rotary, Execute),
        false,
    );
    sweep(
        "norm execute",
        |n| ReferenceFaultPlan::new().fail_numerical_on_call(RmsNormalization, Execute, n),
        |e| numerical(e, RmsNormalization, Execute),
        false,
    );
    sweep(
        "residual execute",
        |n| ReferenceFaultPlan::new().fail_numerical_on_call(Residual, Execute, n),
        |e| numerical(e, Residual, Execute),
        false,
    );
    sweep(
        "linear execute",
        |n| ReferenceFaultPlan::new().fail_execute_linear_on_call(n),
        |e| e.operation() == ReferenceOperation::ExecuteLinear,
        false,
    );
}

#[test]
fn synchronize_failures_of_every_primitive_leave_the_cache_untouched() {
    use NumericalExecutionOperation::Synchronize;
    use NumericalPrimitive::*;
    sweep(
        "prefix sync",
        |n| ReferenceFaultPlan::new().fail_numerical_on_call(PrefixAttention, Synchronize, n),
        |e| numerical(e, PrefixAttention, Synchronize),
        false,
    );
    sweep(
        "rotary sync",
        |n| ReferenceFaultPlan::new().fail_numerical_on_call(Rotary, Synchronize, n),
        |e| numerical(e, Rotary, Synchronize),
        false,
    );
    sweep(
        "norm sync",
        |n| ReferenceFaultPlan::new().fail_numerical_on_call(RmsNormalization, Synchronize, n),
        |e| numerical(e, RmsNormalization, Synchronize),
        false,
    );
    sweep(
        "residual sync",
        |n| ReferenceFaultPlan::new().fail_numerical_on_call(Residual, Synchronize, n),
        |e| numerical(e, Residual, Synchronize),
        false,
    );
    sweep(
        "linear sync",
        |n| ReferenceFaultPlan::new().fail_synchronize_linear_on_call(n),
        |e| e.operation() == ReferenceOperation::SynchronizeLinear,
        false,
    );
}

#[test]
fn activation_commit_failures_leave_the_cache_untouched() {
    for successful in 0..7 {
        let (_d, mut r, input, kv) = setup(ReferenceFaultPlan::new());
        let baseline = r.activation_store.resident_bytes();
        r.activation_store.fail_commit_after_for_test(successful);
        assert!(step(&mut r, input, 0, kv).is_err(), "commit {successful}");
        assert_recovered(&mut r, input, kv, baseline, &format!("commit {successful}"));
    }
    let (_d, mut r, input, kv) = setup(ReferenceFaultPlan::new());
    r.activation_store.fail_commit_after_for_test(7);
    ok(step(&mut r, input, 0, kv));
    assert_eq!(committed(&r, kv), 1);
}

#[test]
fn commit_extension_failure_evicts_the_output_and_keeps_the_row_uncommitted() {
    let (_d, mut r, input, kv) = setup(ReferenceFaultPlan::new());
    let baseline = r.activation_store.resident_bytes();
    r.kv_cache_store.fail_next_commit_extension_for_test();
    assert!(matches!(
        step(&mut r, input, 0, kv),
        Err(RuntimeError::KvAttention(error)) if matches!(*error, KvAttentionError::Commit { .. })
    ));
    assert_recovered(&mut r, input, kv, baseline, "commit_extension");
}

#[test]
fn release_failure_while_cleaning_up_a_commit_extension_failure_quarantines() {
    let filter: Filter =
        |e| e.operation() == ReferenceOperation::Memory(DeviceMemoryOperation::Release);
    let (_d, mut clean, input, kv) = setup(ReferenceFaultPlan::new());
    let before = count(&clean, filter);
    clean.kv_cache_store.fail_next_commit_extension_for_test();
    assert!(step(&mut clean, input, 0, kv).is_err());
    let calls = count(&clean, filter) - before;
    assert!(calls > 0);
    let (_d, mut r, input, kv) =
        setup(ReferenceFaultPlan::new().fail_release_on_call(before + calls));
    let baseline = r.activation_store.resident_bytes();
    r.kv_cache_store.fail_next_commit_extension_for_test();
    assert!(matches!(
        step(&mut r, input, 0, kv),
        Err(RuntimeError::AttentionCleanup { .. })
    ));
    assert_eq!(r.activation_store.quarantined_bytes(), 16);
    assert_eq!(committed(&r, kv), 0);
    assert_no_extension(&mut r, kv);
    assert_eq!(r.activation_store.resident_bytes(), baseline);
    let out = ok(step(&mut r, input, 0, kv));
    assert_close(&floats(&r, out), &reference(1)[0], "after quarantine");
}

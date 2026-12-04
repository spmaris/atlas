use super::*;
use crate::KvCacheRole;
use crate::{
    ActivationStoreCapacity, DeviceStoreCapacity, HostStoreCapacity, KvCacheGeometry,
    KvCacheStoreCapacity, KvCacheStoreError, KvCacheViewError, RuntimeDeviceCapacity,
};
use atlas_backend::NumericalPrimitive as Primitive;
use atlas_backend_cpu::{
    DeviceMemoryOutcome, ReferenceDeviceMemory, ReferenceFaultPlan, ReferenceOperation,
};
use atlas_core::{ExecutionTraceId, StoredDType, TokenId, TokenPosition};

use crate::fixture::{self, f32_values, ok, same_bits, tiny};

const SEED: u64 = 0x5eed_1a7e;
const ROWS: u64 = 4;
const WINDOW_ONLY_LAYER: usize = 0;

fn context(position: u64) -> ExecutionContext {
    ExecutionContext::new(
        ExecutionTraceId::new(6253),
        TokenId::new(0),
        TokenPosition::new(position),
    )
}

type Reference = Runtime<ReferenceDeviceMemory>;

fn setup(faults: ReferenceFaultPlan) -> (fixture::Tiny, Reference, ActivationId, KvCacheId) {
    setup_rows(faults, ROWS)
}

fn setup_rows(
    faults: ReferenceFaultPlan,
    rows: u64,
) -> (fixture::Tiny, Reference, ActivationId, KvCacheId) {
    let t = tiny(SEED);
    let index = t.index();
    let plan = fixture::attention_model(&index, &t.args, WINDOW_ONLY_LAYER);
    let mut r = ok(Runtime::new(
        plan,
        index,
        HostStoreCapacity::new(1 << 22),
        ok(ok(RuntimeDeviceCapacity::new(
            DeviceStoreCapacity::new(1 << 22),
            ActivationStoreCapacity::new(1 << 16),
        ))
        .with_kv_caches(KvCacheStoreCapacity::new(1 << 14))),
        ReferenceDeviceMemory::with_reported_capacity_and_fault_plan(1 << 24, faults),
    ));
    let mut input = None;
    for action in ok(r.next_actions(
        0,
        Some(OperationInput::Token {
            execution: context(0),
        }),
        None,
    )) {
        if let SchedulerActionOutcome::Executed { activation, .. } =
            ok(r.execute_embedding_scheduler_action(action))
        {
            input = Some(activation);
        }
    }
    let input = match input {
        Some(v) => v,
        None => panic!("the embedding produced no activation"),
    };
    for action in ok(r.next_actions(
        1,
        Some(OperationInput::Activation {
            execution: context(0),
            activation: input,
        }),
        None,
    )) {
        if !matches!(action, SchedulerAction::Execute { .. }) {
            ok(r.execute_attention_scheduler_action(action));
        }
    }
    let head_dim = t.args.head_dim as u64;
    let kv = ok(r.create_kv_cache(KvCacheGeometry::new(
        0,
        KvCacheRole::KeyValue,
        rows,
        1,
        head_dim,
        StoredDType::F32,
    )));
    (t, r, input, kv)
}

fn step(
    r: &mut Reference,
    input: ActivationId,
    position: u64,
    kv: KvCacheId,
) -> Result<SchedulerActionOutcome, RuntimeError> {
    r.execute_attention_scheduler_action(SchedulerAction::Execute {
        operation_index: 1,
        input: OperationInput::ActivationWithKvCache {
            execution: context(position),
            activation: input,
            kv_cache: kv,
        },
    })
}

fn output(outcome: SchedulerActionOutcome) -> ActivationId {
    match outcome {
        SchedulerActionOutcome::Executed { activation, .. } => activation,
        other => panic!("unexpected outcome {other:?}"),
    }
}

fn read(r: &Reference, id: ActivationId) -> Vec<f32> {
    let a = match r.activation_store().activation(id) {
        Some(v) => v,
        None => panic!("activation {id:?} is not resident"),
    };
    f32_values(&ok(r.device_memory().read_allocation_bytes(
        a.allocations()[a.span().allocation_index()].allocation(),
        a.span().offset(),
        a.span().length(),
    )))
}

fn committed(r: &Reference, kv: KvCacheId) -> Option<u64> {
    r.kv_cache_store.cache(kv).map(|c| c.committed_rows())
}

fn assert_recovered(r: &mut Reference, kv: KvCacheId, rows: u64, resident: u64, label: &str) {
    assert_eq!(committed(r, kv), Some(rows), "{label}");
    assert!(
        matches!(
            r.kv_cache_store.extension_view_mut(kv),
            Err(KvCacheViewError::Store(
                KvCacheStoreError::MissingExtension { .. }
            ))
        ),
        "{label}: an extension is still open"
    );
    assert_eq!(r.activation_store.resident_bytes(), resident, "{label}");
    assert_eq!(r.activation_store.reserved_bytes(), 0, "{label}");
    assert_eq!(r.activation_store.quarantined_bytes(), 0, "{label}");
}

#[test]
fn position_zero_with_a_cache_equals_the_uncached_operation_bit_for_bit() {
    let (_t, mut cached, input, kv) = setup(ReferenceFaultPlan::new());
    let (_t, mut plain, plain_input, _) = setup(ReferenceFaultPlan::new());
    let with_cache = output(ok(step(&mut cached, input, 0, kv)));
    let without = output(ok(plain.execute_attention_scheduler_action(
        SchedulerAction::Execute {
            operation_index: 1,
            input: OperationInput::Activation {
                execution: context(0),
                activation: plain_input,
            },
        },
    )));
    same_bits(
        &read(&cached, with_cache),
        &read(&plain, without),
        "position 0 output",
    );
    assert_eq!(committed(&cached, kv), Some(1));
}

#[test]
fn consecutive_positions_commit_one_row_each() {
    let (_t, mut r, input, kv) = setup(ReferenceFaultPlan::new());
    for position in 0..ROWS {
        let out = output(ok(step(&mut r, input, position, kv)));
        assert!(read(&r, out).iter().all(|v| v.is_finite()));
        assert_eq!(committed(&r, kv), Some(position + 1));
    }
}

#[test]
fn a_position_other_than_the_committed_rows_is_refused_without_side_effects() {
    let (_t, mut r, input, kv) = setup(ReferenceFaultPlan::new());
    ok(step(&mut r, input, 0, kv));
    let resident = r.activation_store.resident_bytes();
    let events = ok(r.device_memory().probe().timeline()).len();
    for position in [0_u64, 2, 3] {
        match step(&mut r, input, position, kv) {
            Err(RuntimeError::KvAttention(error)) => assert!(
                matches!(*error, KvAttentionError::PositionMismatch { .. }),
                "position {position}: {error:?}"
            ),
            other => panic!("position {position}: expected PositionMismatch, got {other:?}"),
        }
        assert_recovered(&mut r, kv, 1, resident, &format!("position {position}"));
    }
    assert_eq!(ok(r.device_memory().probe().timeline()).len(), events);
}

#[test]
fn a_position_above_zero_without_a_cache_is_still_refused() {
    let (_t, mut r, input, _kv) = setup(ReferenceFaultPlan::new());
    let direct = r.execute_attention_scheduler_action(SchedulerAction::Execute {
        operation_index: 1,
        input: OperationInput::Activation {
            execution: context(1),
            activation: input,
        },
    });
    assert!(matches!(
        direct,
        Err(RuntimeError::PositionRequiresSequenceState {
            operation: 1,
            position: 1
        })
    ));
}

#[test]
fn a_full_cache_is_refused_before_any_staging() {
    let (_t, mut r, input, kv) = setup(ReferenceFaultPlan::new());
    for position in 0..ROWS {
        ok(step(&mut r, input, position, kv));
    }
    let resident = r.activation_store.resident_bytes();
    assert!(step(&mut r, input, ROWS, kv).is_err());
    assert_recovered(&mut r, kv, ROWS, resident, "full cache");
}

#[test]
fn every_publication_commit_failure_cancels_the_extension() {
    for position in [0_u64, 1] {
        let mut failed = 0;
        for successful in 0..16 {
            let (_t, mut r, input, kv) = setup(ReferenceFaultPlan::new());
            for earlier in 0..position {
                ok(step(&mut r, input, earlier, kv));
            }
            let baseline = r.activation_store.resident_bytes();
            r.activation_store.fail_commit_after_for_test(successful);
            if step(&mut r, input, position, kv).is_err() {
                failed += 1;
                assert_recovered(
                    &mut r,
                    kv,
                    position,
                    baseline,
                    &format!("position {position} commit {successful}"),
                );
            }
        }
        assert!(failed >= 10, "position {position}: only {failed} failures");
    }
}

const CALLS: [(Primitive, u64, u64); 5] = [
    (Primitive::BlockScaledFp8Linear, 6, 5),
    (Primitive::RmsNormalization, 2, 2),
    (Primitive::UnweightedRmsNormalization, 1, 1),
    (Primitive::TailRotary, 3, 3),
    (Primitive::SinkAttention, 1, 1),
];

#[test]
fn the_fault_table_counts_equal_the_calls_of_a_fault_free_step() {
    use atlas_backend::NumericalExecutionOperation as Stage;
    let (_t, mut r, input, kv) = setup(ReferenceFaultPlan::new());
    let waits_before =
        crate::runtime::tests::count_waits(&ok(r.device_memory().probe().timeline()));
    ok(step(&mut r, input, 0, kv));
    let timeline = ok(r.device_memory().probe().timeline());
    let completed = |primitive: Primitive, phase: Stage| {
        timeline
            .iter()
            .filter(|e| {
                e.outcome() == DeviceMemoryOutcome::Completed
                    && e.operation()
                        == ReferenceOperation::Numerical {
                            primitive,
                            operation: phase,
                        }
            })
            .count() as u64
    };
    let mut listed = 0;
    let mut listed_waits = 0;
    for (primitive, executes, synchronizes) in CALLS {
        assert_eq!(
            completed(primitive, Stage::Execute),
            executes,
            "{primitive:?}"
        );
        listed += executes;
        listed_waits += synchronizes;
    }
    let all = timeline
        .iter()
        .filter(|e| {
            e.outcome() == DeviceMemoryOutcome::Completed
                && matches!(e.operation(), ReferenceOperation::Numerical { .. })
        })
        .count() as u64;
    assert_eq!(all, listed, "a primitive is missing from the table");
    assert_eq!(
        crate::runtime::tests::count_waits(&timeline) - waits_before,
        listed_waits,
        "the waits of the step differ from the table"
    );
}

#[test]
fn a_backend_failure_in_any_step_cancels_the_extension() {
    use atlas_backend::NumericalExecutionOperation as Stage;
    for (primitive, executes, _) in CALLS {
        for call in 1..=executes {
            let faults = ReferenceFaultPlan::new().fail_numerical_on_call(primitive, call);
            let (t, mut r, input, kv) = setup(faults);
            let baseline = r.activation_store.resident_bytes();
            let error = step(&mut r, input, 0, kv);
            assert!(
                matches!(
                    &error,
                    Err(RuntimeError::AttentionBackend {
                        phase: Stage::Execute,
                        source: atlas_backend::BackendError::ReferenceNumericalFault {
                            primitive: p,
                            call: c,
                            ..
                        },
                        ..
                    }) if *p == primitive && *c == call
                ),
                "{primitive:?} Execute {call}: the injected fault did not fire: {error:?}"
            );
            assert_recovered(
                &mut r,
                kv,
                0,
                baseline,
                &format!("{primitive:?} Execute {call} of {}", t.args.dim),
            );
        }
    }
    let (_t, mut clean, input, kv) = setup(ReferenceFaultPlan::new());
    let before = crate::runtime::tests::count_waits(&ok(clean.device_memory().probe().timeline()));
    ok(step(&mut clean, input, 0, kv));
    let total = crate::runtime::tests::count_waits(&ok(clean.device_memory().probe().timeline()));
    assert!(total > before);
    for k in before + 1..=total {
        let (t, mut r, input, kv) = setup(ReferenceFaultPlan::new().fail_wait_on_call(k));
        let baseline = r.activation_store.resident_bytes();
        let error = step(&mut r, input, 0, kv);
        assert!(
            matches!(
                &error,
                Err(RuntimeError::AttentionBackend {
                    phase: Stage::Synchronize,
                    source: atlas_backend::BackendError::ReferenceMemoryFault {
                        operation: atlas_backend::DeviceMemoryOperation::Synchronize,
                        call,
                    },
                    ..
                }) if *call == k
            ),
            "wait {k}: the injected fault did not fire: {error:?}"
        );
        assert_recovered(
            &mut r,
            kv,
            0,
            baseline,
            &format!("wait {k} of {}", t.args.dim),
        );
    }
}

#[test]
fn a_commit_extension_failure_keeps_the_row_uncommitted_and_a_retry_succeeds() {
    let (_t, mut r, input, kv) = setup(ReferenceFaultPlan::new());
    let baseline = r.activation_store.resident_bytes();
    r.kv_cache_store.fail_next_commit_extension_for_test();
    assert!(matches!(
        step(&mut r, input, 0, kv),
        Err(RuntimeError::KvAttention(error)) if matches!(*error, KvAttentionError::Commit { .. })
    ));
    assert_recovered(&mut r, kv, 0, baseline, "commit_extension");
    ok(step(&mut r, input, 0, kv));
    assert_eq!(committed(&r, kv), Some(1));
}

fn overwrite_row(r: &mut Reference, kv: KvCacheId, row: u64, head_dim: u64, value: f32) {
    let bytes: Vec<u8> = (0..head_dim).flat_map(|_| value.to_le_bytes()).collect();
    ok(r.kv_cache_store.begin_extension(kv, 1));
    let (allocation, _) = ok(r.kv_cache_store.pending_key_value_row_mut(kv));
    ok(r.device_memory.populate_device_allocation_from_host(
        allocation,
        row * head_dim * 4,
        &bytes,
    ));
    ok(r.kv_cache_store.cancel_extension(kv));
}

/// The sink attention call is not recorded with its key view, so the window is
/// observed through its effect: at every position `p` the rows before
/// `p.saturating_sub(7)` must not influence the output (poisoning them with
/// NaN changes nothing, bit for bit) and the first window row must (changing
/// it changes the output). The key count is checked by the backend itself: its
/// geometry holds `min(8, p + 1)` keys and it refuses a view of another length,
/// so every successful step proves that count. The view offset and length are
/// not directly observable with the reference backend.
#[test]
fn the_window_starts_at_the_row_seven_before_the_position_and_holds_at_most_eight_rows() {
    const WINDOW: u64 = 8;
    let (t, ..) = setup_rows(ReferenceFaultPlan::new(), 12);
    let head_dim = t.args.head_dim as u64;
    for position in 0..=10_u64 {
        let first = position.saturating_sub(WINDOW - 1);
        let run = |poison: Option<(std::ops::Range<u64>, f32)>| {
            let (_t, mut r, input, kv) = setup_rows(ReferenceFaultPlan::new(), 12);
            for earlier in 0..position {
                ok(step(&mut r, input, earlier, kv));
            }
            if let Some((rows, value)) = poison {
                for row in rows {
                    overwrite_row(&mut r, kv, row, head_dim, value);
                }
            }
            let out = output(ok(step(&mut r, input, position, kv)));
            read(&r, out)
        };
        let base = run(None);
        assert!(base.iter().all(|v| v.is_finite()), "position {position}");
        let outside = run(Some((0..first, f32::NAN)));
        same_bits(
            &outside,
            &base,
            &format!("position {position} outside rows"),
        );
        if first < position {
            let inside = run(Some((first..first + 1, 0.5)));
            assert!(
                inside
                    .iter()
                    .zip(&base)
                    .any(|(a, b)| a.to_bits() != b.to_bits()),
                "position {position}: row {first} did not reach the attention"
            );
        }
    }
}

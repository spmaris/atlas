use super::*;
use crate::{
    ActivationStoreCapacity, DeviceStoreCapacity, HostStoreCapacity, RuntimeDeviceCapacity,
};
use atlas_backend::{DeviceMemoryOperation, NumericalPrimitive as Primitive};
use atlas_backend_cpu::{
    DeviceMemoryOutcome, ReferenceDeviceMemory, ReferenceFaultPlan, ReleaseKind,
};
use atlas_core::{ExecutionTraceId, ModelPlan, Operation, TokenId, TokenPosition};
use std::collections::BTreeSet;

use crate::{fixture, oracle};
use fixture::{embedding_row, f32_values, ok, same_bits, tiny};
use oracle::config::NumericsMode;
use oracle::model::attention_stages;

const SEED: u64 = 0x5eed_1a7e;
const ACTIVATION_CAPACITY: u64 = 1 << 16;
const PUBLICATIONS: u64 = 12;

fn context(position: u64) -> ExecutionContext {
    ExecutionContext::new(
        ExecutionTraceId::new(6251),
        TokenId::new(0),
        TokenPosition::new(position),
    )
}

type Reference = Runtime<ReferenceDeviceMemory>;

fn setup(
    layer: usize,
    faults: ReferenceFaultPlan,
    activation_capacity: u64,
) -> (fixture::Tiny, Reference) {
    let t = tiny(SEED);
    let index = t.index();
    let plan = fixture::attention_model(&index, &t.args, layer);
    let runtime = ok(Runtime::new(
        plan,
        index,
        HostStoreCapacity::new(1 << 22),
        ok(RuntimeDeviceCapacity::new(
            DeviceStoreCapacity::new(1 << 22),
            ActivationStoreCapacity::new(activation_capacity),
        )),
        ReferenceDeviceMemory::with_reported_capacity_and_fault_plan(1 << 24, faults),
    ));
    (t, runtime)
}

fn prepare(r: &mut Reference) -> ActivationId {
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
    input
}

fn run(
    r: &mut Reference,
    input: ActivationId,
    position: u64,
) -> Result<SchedulerActionOutcome, RuntimeError> {
    r.execute_attention_scheduler_action(SchedulerAction::Execute {
        operation_index: 1,
        input: OperationInput::Activation {
            execution: context(position),
            activation: input,
        },
    })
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

fn executed(outcome: SchedulerActionOutcome) -> ActivationId {
    match outcome {
        SchedulerActionOutcome::Executed { activation, .. } => activation,
        other => panic!("unexpected outcome {other:?}"),
    }
}

fn layers() -> [usize; 3] {
    [0, 1, 2]
}

fn run_steps(
    r: &mut Reference,
    input: ActivationId,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, [Option<ActivationId>; SLOTS]) {
    let execution = context(0);
    let checked = ok(r.validate_latent_attention(
        1,
        OperationInput::Activation {
            execution,
            activation: input,
        },
    ));
    let mut slots = [None; SLOTS];
    let mut m = crate::observability::ExecutionMeasurements::default();
    macro_rules! step {
        ($work:expr, $slot:expr) => {
            ok(r.latent_intermediate(1, execution, &checked, $work, &mut slots, $slot, &mut m))
        };
    }
    macro_rules! retire {
        ($($slot:expr),+) => { $(ok(r.retire_attention(&mut slots, $slot));)+ };
    }
    let qa = step!(LatentWork::QueryDown(input), 0);
    let qr = step!(LatentWork::QueryNorm(qa), 1);
    retire!(0);
    let q0 = step!(LatentWork::QueryUp(qr), 2);
    retire!(1);
    let q1 = step!(LatentWork::HeadNorm(q0), 3);
    retire!(2);
    let q2 = step!(LatentWork::QueryRotary(q1), 4);
    retire!(3);
    let q = read(r, q2);
    let kva = step!(LatentWork::KeyValueDown(input), 5);
    let kv0 = step!(LatentWork::KeyValueNorm(kva), 6);
    retire!(5);
    let kv1 = step!(LatentWork::KeyValueRotary(kv0), 7);
    retire!(6);
    let kv = read(r, kv1);
    let o0 = step!(LatentWork::Attend(q2, kv1), 8);
    retire!(4, 7);
    let o1 = step!(LatentWork::OutputRotary(o0), 9);
    retire!(8);
    let latent = step!(LatentWork::OutputDown(o1), 10);
    retire!(9);
    let pending = ok(r.stage_latent(1, execution, &checked, LatentWork::OutputUp(latent), &mut m));
    assert!(r.drain_attention(&mut slots, None).is_none());
    let out = ok(r.publish_attention(1, execution, pending));
    (q, kv, read(r, out), slots)
}

#[test]
fn every_layer_matches_the_independent_oracle_stage_by_stage_bit_for_bit() {
    for layer in layers() {
        let (t, mut r) = setup(layer, ReferenceFaultPlan::new(), ACTIVATION_CAPACITY);
        let input = prepare(&mut r);
        let x = embedding_row(&t.oracle, &t.args, 0);
        same_bits(&read(&r, input), &x, "attention input is the embedding row");
        let stages = ok(attention_stages(
            &t.oracle,
            &t.args,
            layer,
            &x,
            NumericsMode::F32,
        ));
        let (q, kv, out, slots) = run_steps(&mut r, input);
        assert!(slots.iter().all(Option::is_none), "layer {layer}");
        same_bits(&q, &stages.q, &format!("layer {layer} q"));
        same_bits(&kv, &stages.kv, &format!("layer {layer} kv"));
        same_bits(&out, &stages.attn_out, &format!("layer {layer} attn_out"));
        assert!(
            stages.attn_out.iter().any(|v| *v != 0.0),
            "the fixture must produce a non-trivial output"
        );
    }
}

#[test]
fn the_scheduler_action_publishes_exactly_the_oracle_output_and_nothing_else() {
    for layer in layers() {
        let (t, mut r) = setup(layer, ReferenceFaultPlan::new(), ACTIVATION_CAPACITY);
        let input = prepare(&mut r);
        let hidden = t.args.dim as u64;
        let weights_before = r.device_store().resident_bytes();
        let outcome = ok(run(&mut r, input, 0));
        match &outcome {
            SchedulerActionOutcome::Executed {
                operation_index: 1,
                logical_dtype: StoredDType::F32,
                shape,
                byte_len,
                ..
            } => {
                assert_eq!(*shape, [1, hidden]);
                assert_eq!(*byte_len, hidden * 4);
            }
            other => panic!("unexpected outcome {other:?}"),
        }
        let output = executed(outcome);
        let x = embedding_row(&t.oracle, &t.args, 0);
        let stages = ok(attention_stages(
            &t.oracle,
            &t.args,
            layer,
            &x,
            NumericsMode::F32,
        ));
        same_bits(
            &read(&r, output),
            &stages.attn_out,
            &format!("layer {layer}"),
        );
        assert_eq!(r.activation_store().resident_bytes(), 2 * hidden * 4);
        assert_eq!(r.activation_store().reserved_bytes(), 0);
        assert_eq!(r.activation_store().quarantined_bytes(), 0);
        assert_eq!(r.device_store().resident_bytes(), weights_before);
        same_bits(&read(&r, input), &x, "the input is preserved");
    }
}

#[test]
fn position_above_zero_is_refused_before_any_staging_or_allocation() {
    let (_t, mut r) = setup(1, ReferenceFaultPlan::new(), ACTIVATION_CAPACITY);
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
        None => panic!("embedding"),
    };
    let events_before = ok(r.device_memory().probe().timeline()).len();
    let memory_before = ok(r.device_memory().probe().events()).len();
    let resident = r.activation_store().resident_bytes();
    let host_before = r.host_store().resident_bytes();
    let device_before = r.device_store().resident_bytes();
    let group = WeightGroupId::new(1);
    let state_before = r.residency_state(group);
    for position in [1_u64, 2, 1 << 40] {
        let planned = r.next_actions(
            1,
            Some(OperationInput::Activation {
                execution: context(position),
                activation: input,
            }),
            None,
        );
        assert!(
            matches!(
                planned,
                Err(RuntimeError::PositionRequiresSequenceState { operation: 1, position: p })
                    if p == position
            ),
            "position {position}: {planned:?}"
        );
        let direct = run(&mut r, input, position);
        assert!(
            matches!(
                direct,
                Err(RuntimeError::PositionRequiresSequenceState { operation: 1, position: p })
                    if p == position
            ),
            "direct execution at {position}: {direct:?}"
        );
    }
    assert_eq!(
        ok(r.device_memory().probe().timeline()).len(),
        events_before
    );
    assert_eq!(ok(r.device_memory().probe().events()).len(), memory_before);
    assert_eq!(r.activation_store().resident_bytes(), resident);
    assert_eq!(r.activation_store().reserved_bytes(), 0);
    assert_eq!(r.residency_state(group), state_before);
    assert!(
        r.device_store().group(group).is_none(),
        "nothing was staged"
    );
    assert_eq!(r.device_store().resident_bytes(), device_before);
    assert_eq!(r.host_store().resident_bytes(), host_before);
    assert!(
        r.next_actions(
            1,
            Some(OperationInput::Activation {
                execution: context(0),
                activation: input,
            }),
            None,
        )
        .is_ok()
    );
}

#[test]
fn an_unstaged_group_is_a_typed_device_state_error_with_no_allocation() {
    let (_t, mut r) = setup(0, ReferenceFaultPlan::new(), ACTIVATION_CAPACITY);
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
        None => panic!("embedding"),
    };
    let before = ok(r.device_memory().probe().events()).len();
    assert!(matches!(
        run(&mut r, input, 0),
        Err(RuntimeError::DeviceStateNotReady { .. })
    ));
    assert_eq!(ok(r.device_memory().probe().events()).len(), before);
}

fn assert_only_the_input_remains(r: &Reference, hidden: u64, label: &str) {
    assert_eq!(r.activation_store().resident_bytes(), hidden * 4, "{label}");
    assert_eq!(r.activation_store().reserved_bytes(), 0, "{label}");
    assert_eq!(r.activation_store().quarantined_bytes(), 0, "{label}");
}

#[test]
fn every_publication_commit_failure_cleans_up_without_publishing() {
    for layer in [0, 1] {
        for successful in 0..PUBLICATIONS {
            let (t, mut r) = setup(layer, ReferenceFaultPlan::new(), ACTIVATION_CAPACITY);
            let input = prepare(&mut r);
            let probe = r.device_memory().probe();
            let weights = r.device_store().resident_bytes();
            let allocated_before = ok(probe.events())
                .iter()
                .filter(|e| e.operation() == DeviceMemoryOperation::Allocate)
                .count();
            r.activation_store.fail_commit_after_for_test(successful);
            let error = match run(&mut r, input, 0) {
                Err(e) => e,
                Ok(_) => panic!("commit {successful} must fail"),
            };
            assert!(
                matches!(
                    error,
                    RuntimeError::ActivationStore {
                        source: ActivationStoreError::AccountingOverflow,
                        ..
                    }
                ),
                "layer {layer} commit {successful}: {error:?}"
            );
            assert_only_the_input_remains(&r, t.args.dim as u64, &format!("commit {successful}"));
            assert_eq!(r.device_store().resident_bytes(), weights);
            let events = ok(probe.events());
            let allocated = events
                .iter()
                .filter(|e| e.operation() == DeviceMemoryOperation::Allocate)
                .count()
                - allocated_before;
            let releases: Vec<_> = events
                .iter()
                .filter(|e| e.operation() == DeviceMemoryOperation::Release)
                .collect();
            assert_eq!(releases.len(), allocated, "commit {successful}");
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
}

fn release_failures(error: &RuntimeError, found: &mut Vec<u64>) {
    match error {
        RuntimeError::ActivationRelease {
            source: atlas_backend::BackendError::ReferenceMemoryFault { call, .. },
            ..
        } => found.push(*call),
        RuntimeError::AttentionCleanup { primary, secondary } => {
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
    let (t, mut baseline) = setup(1, ReferenceFaultPlan::new(), ACTIVATION_CAPACITY);
    let input = prepare(&mut baseline);
    let probe = baseline.device_memory().probe();
    let before = ok(probe.events())
        .iter()
        .filter(|e| e.operation() == DeviceMemoryOperation::Release)
        .count() as u64;
    ok(run(&mut baseline, input, 0));
    let releases: Vec<_> = ok(probe.events())
        .into_iter()
        .filter(|e| e.operation() == DeviceMemoryOperation::Release)
        .collect();
    let total = releases.len() as u64 - before;
    assert_eq!(total, 11);
    for n in 1..=total {
        let expected = &releases[(before + n - 1) as usize];
        let (_t, mut r) = setup(
            1,
            ReferenceFaultPlan::new().fail_release_on_call(before + n),
            ACTIVATION_CAPACITY,
        );
        let input = prepare(&mut r);
        let probe = r.device_memory().probe();
        let error = match run(&mut r, input, 0) {
            Err(e) => e,
            Ok(_) => panic!("release {n} must fail"),
        };
        let mut found = Vec::new();
        release_failures(&error, &mut found);
        assert_eq!(
            found,
            vec![before + n],
            "release {n}: exactly the injected failure, none fabricated or dropped: {error:?}"
        );
        assert_eq!(r.activation_store().reserved_bytes(), 0, "release {n}");
        assert_eq!(
            r.activation_store().quarantined_bytes(),
            expected.byte_len(),
            "release {n}: the uncertain allocation stays withheld"
        );
        assert_eq!(
            r.activation_store().resident_bytes(),
            t.args.dim as u64 * 4,
            "release {n}"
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
fn a_commit_failure_with_a_failing_cleanup_keeps_both_errors() {
    let (_t, mut r) = setup(
        0,
        ReferenceFaultPlan::new().fail_release_on_call(1),
        ACTIVATION_CAPACITY,
    );
    let input = prepare(&mut r);
    r.activation_store.fail_commit_after_for_test(0);
    let error = match run(&mut r, input, 0) {
        Err(e) => e,
        Ok(_) => panic!("must fail"),
    };
    let mut found = Vec::new();
    release_failures(&error, &mut found);
    assert_eq!(found.len(), 1, "{error:?}");
    let mut saw_commit = false;
    let mut stack = vec![&error];
    while let Some(current) = stack.pop() {
        match current {
            RuntimeError::ActivationStore {
                source: ActivationStoreError::AccountingOverflow,
                ..
            } => saw_commit = true,
            RuntimeError::AttentionCleanup { primary, secondary } => {
                stack.push(primary);
                stack.push(secondary);
            }
            RuntimeError::ActivationCleanup { primary, .. } => stack.push(primary),
            _ => {}
        }
    }
    assert!(saw_commit, "the primary failure survives: {error:?}");
    assert_eq!(r.activation_store().reserved_bytes(), 0);
    assert!(r.activation_store().quarantined_bytes() > 0);
}

const CALLS: [(Primitive, u64); 5] = [
    (Primitive::BlockScaledFp8Linear, 6),
    (Primitive::RmsNormalization, 2),
    (Primitive::UnweightedRmsNormalization, 1),
    (Primitive::TailRotary, 3),
    (Primitive::SinkAttention, 1),
];

#[test]
fn every_backend_execute_and_synchronize_failure_leaves_nothing_behind() {
    use atlas_backend::NumericalExecutionOperation as Stage;
    for (primitive, executes) in CALLS {
        for call in 1..=executes {
            let (t, mut r) = setup(
                1,
                ReferenceFaultPlan::new().fail_numerical_on_call(primitive, call),
                ACTIVATION_CAPACITY,
            );
            let input = prepare(&mut r);
            let probe = r.device_memory().probe();
            let error = match run(&mut r, input, 0) {
                Err(e) => e,
                Ok(_) => panic!("{primitive:?} Execute {call} must fail"),
            };
            assert!(
                matches!(
                    &error,
                    RuntimeError::AttentionBackend {
                        operation: 1,
                        phase: Stage::Execute,
                        source: atlas_backend::BackendError::ReferenceNumericalFault {
                            primitive: p,
                            call: c,
                            ..
                        },
                    } if *p == primitive && *c == call
                ),
                "{primitive:?} Execute {call}: {error:?}"
            );
            assert_only_the_input_remains(
                &r,
                t.args.dim as u64,
                &format!("{primitive:?} Execute {call}"),
            );
            let leaked = ok(probe.events())
                .iter()
                .filter(|e| e.operation() == DeviceMemoryOperation::Release)
                .count();
            assert!(
                leaked >= 1,
                "the failed step's staged allocation is released"
            );
        }
    }
    let (before, total) = {
        let (_t, mut clean) = setup(1, ReferenceFaultPlan::new(), ACTIVATION_CAPACITY);
        let input = prepare(&mut clean);
        let before =
            crate::runtime::tests::count_waits(&ok(clean.device_memory().probe().timeline()));
        ok(run(&mut clean, input, 0));
        let total =
            crate::runtime::tests::count_waits(&ok(clean.device_memory().probe().timeline()));
        (before, total)
    };
    assert_eq!(total - before, 12);
    for k in before + 1..=total {
        let (t, mut r) = setup(
            1,
            ReferenceFaultPlan::new().fail_wait_on_call(k),
            ACTIVATION_CAPACITY,
        );
        let input = prepare(&mut r);
        let probe = r.device_memory().probe();
        let error = match run(&mut r, input, 0) {
            Err(e) => e,
            Ok(_) => panic!("wait {k} must fail"),
        };
        assert!(
            matches!(
                &error,
                RuntimeError::AttentionBackend {
                    operation: 1,
                    phase: Stage::Synchronize,
                    source: atlas_backend::BackendError::ReferenceMemoryFault {
                        operation: DeviceMemoryOperation::Synchronize,
                        call,
                    },
                } if *call == k
            ),
            "wait {k}: {error:?}"
        );
        assert_only_the_input_remains(&r, t.args.dim as u64, &format!("wait {k}"));
        let leaked = ok(probe.events())
            .iter()
            .filter(|e| e.operation() == DeviceMemoryOperation::Release)
            .count();
        assert!(
            leaked >= 1,
            "the failed step's staged allocation is released"
        );
    }
}

#[test]
fn a_primary_backend_failure_and_a_cleanup_failure_stay_typed_and_quarantine() {
    let (t, mut r) = setup(
        1,
        ReferenceFaultPlan::new()
            .fail_numerical_on_call(Primitive::SinkAttention, 1)
            .fail_release_on_call(8),
        ACTIVATION_CAPACITY,
    );
    let input = prepare(&mut r);
    let error = match run(&mut r, input, 0) {
        Err(e) => e,
        Ok(_) => panic!("must fail"),
    };
    let mut found = Vec::new();
    release_failures(&error, &mut found);
    assert_eq!(found.len(), 1, "{error:?}");
    let mut primary_seen = false;
    let mut stack = vec![&error];
    while let Some(current) = stack.pop() {
        match current {
            RuntimeError::AttentionBackend {
                source: atlas_backend::BackendError::ReferenceNumericalFault { primitive, .. },
                ..
            } => primary_seen |= *primitive == Primitive::SinkAttention,
            RuntimeError::AttentionCleanup { primary, secondary } => {
                stack.push(primary);
                stack.push(secondary);
            }
            RuntimeError::ActivationCleanup { primary, .. } => stack.push(primary),
            _ => {}
        }
    }
    assert!(primary_seen, "{error:?}");
    assert_eq!(r.activation_store().reserved_bytes(), 0);
    assert!(r.activation_store().quarantined_bytes() > 0);
    assert!(r.activation_store().resident_bytes() <= 2 * t.args.dim as u64 * 4);
}

#[test]
fn insufficient_activation_capacity_is_typed_and_cleans_up() {
    let (t, mut r) = setup(1, ReferenceFaultPlan::new(), 128 * 4 * 3);
    let input = prepare(&mut r);
    let error = match run(&mut r, input, 0) {
        Err(e) => e,
        Ok(_) => panic!("capacity must run out"),
    };
    let mut stack = vec![&error];
    let mut capacity = false;
    while let Some(current) = stack.pop() {
        match current {
            RuntimeError::InsufficientActivationCapacity { .. } => capacity = true,
            RuntimeError::AttentionCleanup { primary, secondary } => {
                stack.push(primary);
                stack.push(secondary);
            }
            _ => {}
        }
    }
    assert!(capacity, "{error:?}");
    assert_only_the_input_remains(&r, t.args.dim as u64, "capacity");
}

#[test]
fn measurements_cover_every_backend_call() {
    let (_t, mut r) = setup(1, ReferenceFaultPlan::new(), ACTIVATION_CAPACITY);
    let input = prepare(&mut r);
    let mut m = crate::observability::ExecutionMeasurements::default();
    let action = SchedulerAction::Execute {
        operation_index: 1,
        input: OperationInput::Activation {
            execution: context(0),
            activation: input,
        },
    };
    ok(r.execute_attention_scheduler_action_measured(action, &mut m));
    assert!(m.execution_nanoseconds > 0);
    assert!(m.synchronization_nanoseconds > 0);
    assert!(!m.measurement_saturated);
}

#[test]
fn dense_attention_plans_are_untouched_by_latent_sink_dispatch() {
    let (_t, mut r) = setup(0, ReferenceFaultPlan::new(), ACTIVATION_CAPACITY);
    let input = prepare(&mut r);
    r.plan = std::sync::Arc::new(ok(ModelPlan::new(
        "unsupported",
        r.plan.tensors().cloned().collect(),
        r.plan.weight_groups().cloned().collect(),
        vec![
            Operation::new(OperationKind::Embedding, vec![WeightGroupId::new(0)]),
            Operation::with_attention(0, WeightGroupId::new(1), AttentionPlan::Unsupported),
        ],
    )));
    assert!(matches!(
        run(&mut r, input, 0),
        Err(RuntimeError::AttentionContract { operation: 1 })
    ));
}

#[test]
fn each_intermediate_is_retired_right_after_its_last_use() {
    let (_t, mut r) = setup(1, ReferenceFaultPlan::new(), ACTIVATION_CAPACITY);
    let input = prepare(&mut r);
    let probe = r.device_memory().probe();
    let before = ok(probe.events()).len();
    ok(run(&mut r, input, 0));
    let events: Vec<_> = ok(probe.events()).into_iter().skip(before).collect();
    let mut index_of = std::collections::BTreeMap::new();
    let mut sequence = Vec::new();
    for event in &events {
        let serial = match event.allocation() {
            Some(v) => v,
            None => continue,
        };
        match event.operation() {
            DeviceMemoryOperation::Allocate => {
                let index = index_of.len();
                index_of.insert(serial, index);
                sequence.push(format!("A{index}"));
            }
            DeviceMemoryOperation::Release => sequence.push(format!("R{}", index_of[&serial])),
            _ => {}
        }
    }
    let expected = [
        "A0", "A1", "R0", "A2", "R1", "A3", "R2", "A4", "R3", "A5", "A6", "R5", "A7", "R6", "A8",
        "R4", "R7", "A9", "R8", "A10", "R9", "A11", "R10",
    ];
    assert_eq!(sequence, expected);
}

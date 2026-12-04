use atlas_backend::*;
use atlas_backend_cpu::*;
use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_core::*;
use atlas_runtime::*;
mod fixtures {
    include!("../runtime/support/expert.rs");
}
use crate::TEST_LOCK;
use fixtures::*;

type Rt = Runtime<ReferenceDeviceMemory>;

const ROOMY: u64 = 400;
const DEFERRED: StageSynchronization = StageSynchronization::Deferred {
    experts: true,
    rest: false,
};

fn count(r: &Rt, operation: DeviceMemoryOperation) -> u64 {
    let events = ok(r.device_memory().probe().events());
    events.iter().filter(|e| e.operation() == operation).count() as u64
}

fn output_of(outcome: SchedulerActionOutcome) -> ActivationId {
    match outcome {
        SchedulerActionOutcome::Executed { activation, .. } => activation,
        _ => panic!("expected an executed output"),
    }
}

fn barrier_fault(capacity: u64) -> ReferenceFaultPlan {
    let (_d, r, _input, _decision) = fixture(capacity, ReferenceFaultPlan::new());
    ReferenceFaultPlan::new().fail_wait_on_call(count(&r, DeviceMemoryOperation::Synchronize) + 1)
}

fn run_waits(capacity: u64, mode: StageSynchronization) -> (u64, u64) {
    let (_d, r, input, decision) = fixture(capacity, ReferenceFaultPlan::new());
    let setup = count(&r, DeviceMemoryOperation::Synchronize);
    let mut r = r.with_stage_synchronization(mode);
    ok(run(&mut r, input, decision));
    (setup, count(&r, DeviceMemoryOperation::Synchronize) - setup)
}

#[test]
fn per_stage_sync_fault_surfaces_in_the_expert_stage() {
    let _guard = ok(TEST_LOCK.lock());
    let (_d, r, ..) = fixture(80, ReferenceFaultPlan::new());
    assert_eq!(r.stage_synchronization(), StageSynchronization::PerStage);
    let (_d, mut r, input, decision) = fixture(80, barrier_fault(80));
    match run(&mut r, input, decision) {
        Err(RuntimeError::ExpertBackend { phase, .. }) => {
            assert_eq!(phase, NumericalExecutionOperation::Synchronize);
        }
        other => panic!("expected the per-stage synchronize failure, got {other:?}"),
    }
}

#[test]
fn deferred_skips_per_stage_sync_and_matches_per_stage_output() {
    let _guard = ok(TEST_LOCK.lock());
    let (_d, mut r, input, decision) = fixture(80, ReferenceFaultPlan::new());
    let reference = output_of(ok(run(&mut r, input, decision)));
    let expected = read(&r, reference);
    let (setup, per_stage) = run_waits(80, StageSynchronization::PerStage);
    let (_, deferred) = run_waits(80, DEFERRED);
    assert!(
        deferred < per_stage,
        "deferred {deferred} waits, per-stage {per_stage}"
    );
    // A wait fault past the deferred run's last wait is reached per stage only.
    for call in setup + deferred + 1..=setup + per_stage {
        let (_d, r, input, decision) =
            fixture(80, ReferenceFaultPlan::new().fail_wait_on_call(call));
        let mut r = r.with_stage_synchronization(DEFERRED);
        assert_eq!(r.stage_synchronization(), DEFERRED);
        let output = output_of(ok(run(&mut r, input, decision)));
        assert_eq!(read(&r, output), expected, "call {call}");
        assert_eq!(r.activation_store().retiring_bytes(), 0);
    }
}

#[test]
fn barrier_fault_reports_the_range_and_withholds_retiring_bytes() {
    let _guard = ok(TEST_LOCK.lock());
    let (_d, r, input, decision) = fixture(ROOMY, barrier_fault(ROOMY));
    let mut r = r.with_stage_synchronization(DEFERRED);
    match run(&mut r, input, decision.clone()) {
        Err(RuntimeError::DeferredSynchronize(failure)) => {
            assert_eq!(failure.first_operation, 1);
            assert_eq!(failure.last_operation, 1);
            assert!(failure.retiring_bytes > 0);
            assert_eq!(
                failure.retiring_bytes,
                r.activation_store().retiring_bytes()
            );
        }
        other => panic!("expected DeferredSynchronize, got {other:?}"),
    }
    let withheld = r.activation_store().retiring_bytes();
    assert_eq!(r.activation_store().quarantined_bytes(), 0);
    assert_eq!(r.activation_store().reserved_bytes(), 0);
    assert_eq!(r.activation_store().resident_bytes(), 8);
    assert_eq!(r.activation_store().available_bytes(), ROOMY - 8 - withheld);
    let output = output_of(ok(run(&mut r, input, decision)));
    assert_eq!(r.activation_store().retiring_bytes(), 0);
    assert_eq!(read(&r, input), bytes(&[1., 2.]));
    ok(r.evict_activation(output));
}

#[test]
fn release_fault_after_a_successful_barrier_quarantines_the_bytes() {
    let _guard = ok(TEST_LOCK.lock());
    let (_d, r, input, decision) = fixture(80, ReferenceFaultPlan::new().fail_release_on_call(1));
    let mut r = r.with_stage_synchronization(DEFERRED);
    match run(&mut r, input, decision) {
        Err(RuntimeError::ActivationRelease { .. }) => {}
        other => panic!("expected ActivationRelease, got {other:?}"),
    }
    assert!(r.activation_store().quarantined_bytes() > 0);
    assert_eq!(r.activation_store().retiring_bytes(), 0);
    assert_eq!(r.activation_store().reserved_bytes(), 0);
    assert_eq!(read(&r, input), bytes(&[1., 2.]));
}

#[test]
fn retiring_bytes_count_against_capacity_and_a_flush_makes_room() {
    let _guard = ok(TEST_LOCK.lock());
    let mut capacity = 8;
    let (needed, expected) = loop {
        let (_d, mut r, input, decision) = fixture(capacity, ReferenceFaultPlan::new());
        if let Ok(outcome) = run(&mut r, input, decision) {
            break (capacity, read(&r, output_of(outcome)));
        }
        capacity += 4;
        assert!(capacity <= 80, "no capacity fits a per-stage run");
    };
    let (_d, r, input, decision) = fixture(needed, ReferenceFaultPlan::new());
    let before = count(&r, DeviceMemoryOperation::Synchronize);
    let mut r = r.with_stage_synchronization(DEFERRED);
    let output = output_of(ok(run(&mut r, input, decision)));
    assert_eq!(read(&r, output), expected);
    assert_eq!(r.activation_store().retiring_bytes(), 0);
    // Without counting retiring bytes the capacity would never be exceeded; the
    // run needed a barrier before the end of the stage to reserve again.
    assert!(count(&r, DeviceMemoryOperation::Synchronize) - before >= 2);
}

#[test]
fn a_mid_stage_error_under_deferral_leaves_nothing_retiring_or_leaked() {
    let _guard = ok(TEST_LOCK.lock());
    for call in 1..=6 {
        let (_d, r, input, decision) = fixture(
            80,
            ReferenceFaultPlan::new().fail_execute_linear_on_call(call),
        );
        let mut r = r.with_stage_synchronization(DEFERRED);
        let allocated = count(&r, DeviceMemoryOperation::Allocate);
        let released = count(&r, DeviceMemoryOperation::Release);
        assert!(run(&mut r, input, decision).is_err(), "call {call}");
        assert_eq!(r.activation_store().retiring_bytes(), 0, "call {call}");
        assert_eq!(r.activation_store().quarantined_bytes(), 0);
        assert_eq!(r.activation_store().reserved_bytes(), 0);
        assert_eq!(r.activation_store().resident_bytes(), 8);
        assert_eq!(
            count(&r, DeviceMemoryOperation::Allocate) - allocated,
            count(&r, DeviceMemoryOperation::Release) - released,
            "call {call}"
        );
    }
}

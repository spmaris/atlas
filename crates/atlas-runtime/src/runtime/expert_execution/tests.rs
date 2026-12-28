use super::*;
use crate::*;
use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_core::*;
use {atlas_backend::*, atlas_backend_cpu::*};
mod fixtures {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/runtime/support/expert.rs"
    ));
}
use fixtures::*;
#[allow(
    dead_code,
    reason = "the shared-expert fixture is included whole; unit tests use a subset"
)]
mod shared_fixtures {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/runtime/support/shared_expert.rs"
    ));
}
use shared_fixtures::*;
use std::collections::BTreeSet;

const PUBLICATIONS: u64 = 23;
const RELEASES: u64 = 22;

struct Case {
    _directory: tempfile::TempDir,
    runtime: Runtime<ReferenceDeviceMemory>,
    input: ActivationId,
    result: Result<SchedulerActionOutcome, RuntimeError>,
    measurements: ExpertMeasurements,
    setup_events: usize,
}
fn wait_counts() -> (u64, u64) {
    let c = case(Spec::lifecycle(), None, ReferenceFaultPlan::new());
    let during = c.events(DeviceMemoryOperation::Synchronize).len() as u64;
    let total = ok(c.runtime.device_memory().probe().events())
        .iter()
        .filter(|e| e.operation() == DeviceMemoryOperation::Synchronize)
        .count() as u64;
    (total - during, during)
}
fn case(spec: Spec, commit_after: Option<u64>, faults: ReferenceFaultPlan) -> Case {
    let (_directory, mut runtime, input, decision) = shared_fixture(spec, faults);
    let setup_events = ok(runtime.device_memory().probe().events()).len();
    if let Some(successful) = commit_after {
        runtime
            .activation_store
            .fail_commit_after_for_test(successful);
    }
    let mut measurements = ExpertMeasurements::default();
    let result = runtime.execute_expert_scheduler_action(
        SchedulerAction::ExecuteRouted {
            operation_index: 1,
            input: OperationInput::Activation {
                execution: context(1),
                activation: input,
            },
            decision,
        },
        &mut measurements,
    );
    Case {
        _directory,
        runtime,
        input,
        result,
        measurements,
        setup_events,
    }
}
impl Case {
    fn events(&self, operation: DeviceMemoryOperation) -> Vec<DeviceMemoryEvent> {
        ok(self.runtime.device_memory().probe().events())
            .into_iter()
            .skip(self.setup_events)
            .filter(|e| e.operation() == operation)
            .collect()
    }
    fn assert_only_the_input_remains(&self, label: &str) {
        assert_eq!(
            self.runtime.activation_store().resident_bytes(),
            8,
            "{label}"
        );
        assert_eq!(
            self.runtime.activation_store().reserved_bytes(),
            0,
            "{label}"
        );
        assert_eq!(read(&self.runtime, self.input), bytes(&INPUT), "{label}");
    }
    fn assert_one_explicit_release_each(&self, label: &str) {
        let releases: Vec<_> = self
            .events(DeviceMemoryOperation::Release)
            .into_iter()
            .filter(|e| e.release_kind() != Some(ReleaseKind::DropFallback))
            .collect();
        let unique: BTreeSet<_> = releases.iter().filter_map(|e| e.allocation()).collect();
        assert_eq!(unique.len(), releases.len(), "{label}: no double release");
    }
}
fn release_failures(error: &RuntimeError, found: &mut Vec<u64>) {
    match error {
        RuntimeError::ActivationRelease {
            source: BackendError::ReferenceMemoryFault { call, .. },
            ..
        } => found.push(*call),
        RuntimeError::ExpertCleanup { primary, secondary } => {
            release_failures(primary, found);
            release_failures(secondary, found);
        }
        RuntimeError::ActivationCleanup {
            primary, release, ..
        } => {
            release_failures(primary, found);
            if let Some(BackendError::ReferenceMemoryFault { call, .. }) = release.as_deref() {
                found.push(*call);
            }
        }
        _ => {}
    }
}
fn has_numerical_fault(error: &RuntimeError) -> bool {
    match error {
        RuntimeError::ExpertBackend {
            source: BackendError::ReferenceNumericalFault { .. },
            ..
        } => true,
        RuntimeError::ExpertCleanup { primary, secondary } => {
            has_numerical_fault(primary) || has_numerical_fault(secondary)
        }
        RuntimeError::ActivationCleanup { primary, .. } => has_numerical_fault(primary),
        _ => false,
    }
}
#[test]
fn a_clean_shared_run_publishes_twenty_three_activations_and_releases_all_but_the_output() {
    let c = case(Spec::lifecycle(), None, ReferenceFaultPlan::new());
    assert!(c.result.is_ok(), "{:?}", c.result);
    assert_eq!(
        c.events(DeviceMemoryOperation::Allocate).len() as u64,
        PUBLICATIONS
    );
    assert_eq!(
        c.events(DeviceMemoryOperation::Release).len() as u64,
        RELEASES
    );
    c.assert_one_explicit_release_each("clean");
    assert_eq!(c.runtime.activation_store().resident_bytes(), 16);
    assert_eq!(c.runtime.activation_store().quarantined_bytes(), 0);
}
#[test]
fn measurements_count_every_allocation_but_only_routed_experts() {
    let c = case(Spec::lifecycle(), None, ReferenceFaultPlan::new());
    assert!(c.result.is_ok(), "{:?}", c.result);
    let m = c.measurements;
    assert_eq!(m.executed_experts, 3);
    assert_eq!(m.allocated_outputs, PUBLICATIONS);
    assert_eq!(m.quarantined_bytes, 0);
    assert_eq!(m.cleanup, crate::CleanupStatus::Released);
    assert!(!m.measurement_saturated);
}
#[test]
fn every_publication_commit_failure_releases_each_allocation_once_and_publishes_nothing() {
    for successful in 0..PUBLICATIONS {
        let c = case(
            Spec::lifecycle(),
            Some(successful),
            ReferenceFaultPlan::new(),
        );
        let label = format!("commit {successful}");
        match &c.result {
            Err(RuntimeError::ActivationStore {
                source: ActivationStoreError::AccountingOverflow,
                ..
            }) => {}
            other => panic!("{label}: {other:?}"),
        }
        c.assert_only_the_input_remains(&label);
        assert_eq!(
            c.runtime.activation_store().quarantined_bytes(),
            0,
            "{label}"
        );
        let allocations = c.events(DeviceMemoryOperation::Allocate).len() as u64;
        assert_eq!(allocations, successful + 1, "{label}");
        assert_eq!(
            c.events(DeviceMemoryOperation::Release).len() as u64,
            allocations,
            "{label}"
        );
        c.assert_one_explicit_release_each(&label);
    }
    let c = case(
        Spec::lifecycle(),
        Some(PUBLICATIONS),
        ReferenceFaultPlan::new(),
    );
    assert!(
        c.result.is_ok(),
        "the hook must not fire past the last commit"
    );
}
#[test]
fn every_release_failure_is_reported_once_and_quarantines_exactly_those_bytes() {
    let baseline = case(Spec::lifecycle(), None, ReferenceFaultPlan::new());
    let releases = baseline.events(DeviceMemoryOperation::Release);
    assert_eq!(releases.len() as u64, RELEASES);
    let setup_releases = ok(baseline.runtime.device_memory().probe().events())
        .iter()
        .take(baseline.setup_events)
        .filter(|e| e.operation() == DeviceMemoryOperation::Release)
        .count() as u64;
    for call in 1..=RELEASES {
        let expected = &releases[call as usize - 1];
        let c = case(
            Spec::lifecycle(),
            None,
            ReferenceFaultPlan::new().fail_release_on_call(setup_releases + call),
        );
        let label = format!("release {call}");
        let error = match &c.result {
            Err(e) => e,
            Ok(_) => panic!("{label} must fail"),
        };
        let mut found = vec![];
        release_failures(error, &mut found);
        assert_eq!(
            found,
            vec![setup_releases + call],
            "{label}: exactly the injected failure, none fabricated or dropped: {error:?}"
        );
        c.assert_only_the_input_remains(&label);
        assert_eq!(
            c.runtime.activation_store().quarantined_bytes(),
            expected.byte_len(),
            "{label}"
        );
        c.assert_one_explicit_release_each(&label);
    }
}
#[test]
fn every_allocation_failure_cleans_up_and_publishes_nothing() {
    let baseline = case(Spec::lifecycle(), None, ReferenceFaultPlan::new());
    let setup_allocations = ok(baseline.runtime.device_memory().probe().events())
        .iter()
        .take(baseline.setup_events)
        .filter(|e| e.operation() == DeviceMemoryOperation::Allocate)
        .count() as u64;
    for n in 1..=PUBLICATIONS {
        let c = case(
            Spec::lifecycle(),
            None,
            ReferenceFaultPlan::new().fail_allocate_on_call(setup_allocations + n),
        );
        let label = format!("allocation {n}");
        match &c.result {
            Err(RuntimeError::ActivationAllocation { .. }) => {}
            other => panic!("{label}: {other:?}"),
        }
        c.assert_only_the_input_remains(&label);
        assert_eq!(
            c.runtime.activation_store().quarantined_bytes(),
            0,
            "{label}"
        );
        let released = c.events(DeviceMemoryOperation::Release).len() as u64;
        assert_eq!(
            released,
            n - 1,
            "{label}: every earlier allocation released"
        );
        c.assert_one_explicit_release_each(&label);
    }
    let c = case(
        Spec::lifecycle(),
        None,
        ReferenceFaultPlan::new().fail_allocate_on_call(setup_allocations + PUBLICATIONS + 1),
    );
    assert!(c.result.is_ok());
}
#[test]
fn every_backend_call_of_the_shared_expert_fails_typed_and_cleans_up() {
    use NumericalExecutionOperation as Stage;
    // Call ordinals are per primitive: the routed experts use no FP8 calls, so
    // the shared gate, up and down are FP8 calls 1..=3; the fused SiLU and
    // product belong to the shared expert as call 4 (after the three routed ones); the residual additions of the
    // routed experts are calls 1 and 2 and the shared one is call 3; the
    // scale calls are the three routed weights and then the final copy.
    for (primitive, call, last) in [
        (NumericalPrimitive::BlockScaledFp8Linear, 1, 3),
        (NumericalPrimitive::BlockScaledFp8Linear, 2, 3),
        (NumericalPrimitive::BlockScaledFp8Linear, 3, 3),
        (NumericalPrimitive::GatedProduct, 4, 4),
        (NumericalPrimitive::Residual, 3, 3),
        (NumericalPrimitive::Scale, 4, 4),
    ] {
        let phase = Stage::Execute;
        let c = case(
            Spec::lifecycle(),
            None,
            ReferenceFaultPlan::new().fail_numerical_on_call(primitive, call),
        );
        let label = format!("{primitive:?} {phase:?} {call}");
        match &c.result {
            Err(RuntimeError::ExpertBackend {
                phase: actual,
                source:
                    BackendError::ReferenceNumericalFault {
                        primitive: p,
                        call: n,
                        ..
                    },
                ..
            }) if *actual == phase && *p == primitive && *n == call => {}
            other => panic!("{label}: {other:?}"),
        }
        c.assert_only_the_input_remains(&label);
        assert_eq!(
            c.runtime.activation_store().quarantined_bytes(),
            0,
            "{label}"
        );
        let allocations = c.events(DeviceMemoryOperation::Allocate).len();
        assert_eq!(
            c.events(DeviceMemoryOperation::Release).len(),
            allocations,
            "{label}: every allocation released"
        );
        c.assert_one_explicit_release_each(&label);
        assert_eq!(c.measurements.cleanup, crate::CleanupStatus::Released);
        let beyond = case(
            Spec::lifecycle(),
            None,
            ReferenceFaultPlan::new().fail_numerical_on_call(primitive, last + 1),
        );
        assert!(beyond.result.is_ok(), "{label}: call {} exists", last + 1);
    }
    let (before, during) = wait_counts();
    assert!(during > 0, "the run made no waits");
    for k in before + 1..=before + during {
        let c = case(
            Spec::lifecycle(),
            None,
            ReferenceFaultPlan::new().fail_wait_on_call(k),
        );
        let label = format!("wait {k}");
        match &c.result {
            Err(RuntimeError::ExpertBackend {
                phase: Stage::Synchronize,
                source:
                    BackendError::ReferenceMemoryFault {
                        operation: DeviceMemoryOperation::Synchronize,
                        call,
                    },
                ..
            }) if *call == k => {}
            other => panic!("{label}: {other:?}"),
        }
        c.assert_only_the_input_remains(&label);
        assert_eq!(
            c.runtime.activation_store().quarantined_bytes(),
            0,
            "{label}"
        );
        let allocations = c.events(DeviceMemoryOperation::Allocate).len();
        assert_eq!(
            c.events(DeviceMemoryOperation::Release).len(),
            allocations,
            "{label}: every allocation released"
        );
        c.assert_one_explicit_release_each(&label);
        assert_eq!(c.measurements.cleanup, crate::CleanupStatus::Released);
    }
    let beyond = case(
        Spec::lifecycle(),
        None,
        ReferenceFaultPlan::new().fail_wait_on_call(before + during + 1),
    );
    assert!(beyond.result.is_ok(), "wait {} exists", before + during + 1);
}
#[test]
fn a_shared_expert_failure_keeps_the_primary_and_every_cleanup_failure_and_quarantines() {
    let faults = ReferenceFaultPlan::new()
        .fail_numerical_on_call(NumericalPrimitive::BlockScaledFp8Linear, 3);
    let baseline = case(Spec::lifecycle(), None, faults);
    assert!(has_numerical_fault(
        baseline.result.as_ref().expect_err("fault")
    ));
    let released = baseline.events(DeviceMemoryOperation::Release);
    assert_eq!(released.len(), 21);
    for call in 19..=21_u64 {
        let c = case(Spec::lifecycle(), None, faults.fail_release_on_call(call));
        let label = format!("release {call}");
        let error = c.result.as_ref().expect_err("primary");
        assert!(
            has_numerical_fault(error),
            "{label}: primary survives {error:?}"
        );
        let mut found = vec![];
        release_failures(error, &mut found);
        assert_eq!(found, vec![call], "{label}: {error:?}");
        assert_eq!(
            c.runtime.activation_store().quarantined_bytes(),
            released[call as usize - 1].byte_len(),
            "{label}"
        );
        assert_eq!(c.measurements.cleanup, crate::CleanupStatus::Quarantined);
        c.assert_only_the_input_remains(&label);
        c.assert_one_explicit_release_each(&label);
    }
}
#[test]
fn an_unstaged_or_inconsistent_shared_group_refuses_before_any_backend_work() {
    let mut spec = Spec::lifecycle();
    spec.stage_shared = false;
    let (_d, mut r, input, decision) = shared_fixture(spec, ReferenceFaultPlan::new());
    let before = ok(r.device_memory().probe().timeline()).len();
    let error = run(&mut r, input, decision).expect_err("shared group is not resident");
    assert!(
        matches!(
            error,
            RuntimeError::DeviceStateNotReady { group, .. } if group.value() == SHARED_GROUP
        ),
        "{error:?}"
    );
    assert_eq!(ok(r.device_memory().probe().timeline()).len(), before);
    assert_eq!(r.activation_store().resident_bytes(), 8);

    for (tensor, field) in (0..2).flat_map(|t| (0..4).map(move |f| (t, f))) {
        let (_d, mut r, input, decision) =
            shared_fixture(Spec::lifecycle(), ReferenceFaultPlan::new());
        let expected = r
            .weights
            .expected_groups
            .get_mut(&WeightGroupId::new(SHARED_GROUP))
            .expect("group");
        match field {
            0 => expected.tensors[tensor].role = TensorRole::Auxiliary,
            1 => expected.tensors[tensor].stored_dtype = StoredDType::U8,
            2 => expected.tensors[tensor].shape = vec![9, 9],
            _ => expected.tensors[tensor].byte_len += 1,
        };
        let before = ok(r.device_memory().probe().timeline()).len();
        assert!(
            run(&mut r, input, decision).is_err(),
            "tensor {tensor} field {field}"
        );
        assert_eq!(ok(r.device_memory().probe().timeline()).len(), before);
        assert_eq!(r.activation_store().resident_bytes(), 8);
        assert_eq!(r.activation_store().reserved_bytes(), 0);
    }
}
#[test]
fn raw_normalized_and_unit_weights_have_distinct_literal_effects() {
    for (source, normalized, expected) in [
        (RoutingWeightSource::Unit, None, 1.4621172),
        (RoutingWeightSource::RawScore, None, -2.9242344),
        (RoutingWeightSource::Normalized, Some(0.25), 0.3655293),
    ] {
        for placement in [
            RoutingWeightPlacement::BeforeDown,
            RoutingWeightPlacement::AfterDown,
        ] {
            let (_d, mut r, input, _) = fixture(80, ReferenceFaultPlan::new());
            let p = ok(ExpertPlan::new(2, 3, 0., source, placement));
            r.plan = std::sync::Arc::new(ok(ModelPlan::new(
                "expert",
                r.plan.tensors().cloned().collect(),
                r.plan.weight_groups().cloned().collect(),
                vec![
                    r.plan.operations()[0].clone(),
                    Operation::with_routed_weights(
                        OperationKind::SparseExperts { layer: 0 },
                        vec![],
                        vec![
                            WeightGroupId::new(1),
                            WeightGroupId::new(2),
                            WeightGroupId::new(3),
                        ],
                        2,
                    )
                    .with_expert_execution(p),
                ],
            )));
            let decision = RoutingDecision::new(vec![ExpertSelection::new(
                WeightGroupId::new(1),
                0,
                -2.,
                normalized,
            )]);
            let output = match ok(run(&mut r, input, decision)) {
                SchedulerActionOutcome::Executed { activation, .. } => activation,
                _ => panic!("output"),
            };
            assert_eq!(read(&r, output), bytes(&[expected, expected * 2.]));
        }
    }
}
#[test]
fn invalid_selected_metadata_refuses_before_backend_work() {
    for field in 0..4 {
        let (_d, mut r, input, decision) = fixture(80, ReferenceFaultPlan::new());
        let expected = r
            .weights
            .expected_groups
            .get_mut(&WeightGroupId::new(1))
            .expect("group");
        match field {
            0 => expected.tensors[0].role = TensorRole::Auxiliary,
            1 => expected.tensors[0].stored_dtype = StoredDType::U8,
            2 => expected.tensors[0].shape = vec![2, 3],
            _ => expected.tensors[0].byte_len = 20,
        };
        let before = ok(r.device_memory.probe().timeline()).len();
        assert!(run(&mut r, input, decision).is_err());
        assert_eq!(ok(r.device_memory.probe().timeline()).len(), before);
        assert_eq!(r.activation_store.resident_bytes(), 8);
    }
}
/// Refused before anything asks where the experts are.
#[test]
fn a_decision_the_operation_does_not_allow_is_refused() {
    let (_d, r, input, decision) = fixture(80, ReferenceFaultPlan::new());
    let input = OperationInput::Activation {
        execution: context(1),
        activation: input,
    };
    let valid: Vec<ExpertSelection> = decision.selections().collect();
    assert_eq!(valid.len(), 2);
    assert!(r.validate_expert_decision(1, input, &decision).is_ok());
    let [first, second] = [valid[0], valid[1]];
    let with = |group, rank, score| {
        let changed = ExpertSelection::new(group, rank, score, second.normalized_weight());
        RoutingDecision::new(vec![first, changed])
    };
    let (group, rank, score) = (second.group(), second.rank(), second.raw_score());
    assert!(
        r.validate_expert_decision(1, input, &with(group, rank, score))
            .is_ok()
    );
    for (what, refused) in [
        ("no selection", RoutingDecision::new(Vec::new())),
        ("a rank twice", with(group, 0, score)),
        ("a score that is no number", with(group, rank, f32::NAN)),
        ("no expert", with(WeightGroupId::new(0), rank, score)),
        ("an expert twice", with(first.group(), rank, score)),
    ] {
        let result = r.validate_expert_decision(1, input, &refused);
        assert!(result.is_err(), "{what}");
    }
}
#[test]
fn all_intermediate_and_final_commit_failures_preserve_input_and_publish_no_output() {
    for successful in 0..12 {
        let (_d, mut r, input, decision) = fixture(80, ReferenceFaultPlan::new());
        r.activation_store.fail_commit_after_for_test(successful);
        assert!(run(&mut r, input, decision).is_err(), "commit {successful}");
        assert_eq!(r.activation_store.resident_bytes(), 8);
        assert_eq!(r.activation_store.reserved_bytes(), 0);
        assert_eq!(read(&r, input), bytes(&[1., 2.]));
    }
}
#[test]
fn primary_execution_error_and_secondary_cleanup_error_survive_quarantine() {
    let (_d, mut r, input, decision) = fixture(
        80,
        ReferenceFaultPlan::new()
            .fail_execute_linear_on_call(1)
            .fail_release_on_call(1),
    );
    let error = run(&mut r, input, decision).expect_err("primary and cleanup");
    assert!(matches!(error, RuntimeError::ActivationCleanup { .. }));
    assert_eq!(r.activation_store.quarantined_bytes(), 12);
    assert_eq!(read(&r, input), bytes(&[1., 2.]));
    assert_eq!(r.weights.device_store.resident_bytes(), 152);
}

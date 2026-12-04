use super::*;
use crate::{
    ActivationStoreCapacity, DeviceStoreCapacity, HostStoreCapacity, RuntimeDeviceCapacity,
};
use atlas_backend::DeviceMemoryOperation;
use atlas_backend_cpu::{
    AllocationSerial, DeviceMemoryOutcome, ReferenceDeviceMemory, ReferenceFaultPlan, ReleaseKind,
};
use atlas_core::{ExecutionTraceId, TokenPosition};
use atlas_models::synthetic::SyntheticMoeConfig;
use std::collections::{BTreeMap, BTreeSet};

use atlas_testkit::hc_fixture as hc;
use std::fs;

use atlas_testkit::ok;

fn context() -> ExecutionContext {
    ExecutionContext::new(
        ExecutionTraceId::new(6241),
        TokenId::new(3),
        TokenPosition::new(0),
    )
}

fn fixture(faults: ReferenceFaultPlan) -> (tempfile::TempDir, Runtime<ReferenceDeviceMemory>) {
    let config = SyntheticMoeConfig::tiny();
    let (directory, checkpoint, _) = hc::build_hc_checkpoint(&config);
    let plan = hc::build_hc_plan(&config, &checkpoint);
    let runtime = ok(Runtime::new(
        plan,
        checkpoint,
        HostStoreCapacity::new(1 << 20),
        ok(RuntimeDeviceCapacity::new(
            DeviceStoreCapacity::new(1 << 20),
            ActivationStoreCapacity::new(1 << 16),
        )),
        ReferenceDeviceMemory::with_reported_capacity_and_fault_plan(1 << 22, faults),
    ));
    (directory, runtime)
}

/// Allocation count of every activation publication, in publication order:
/// the embedding, then per layer the attention site (`StreamMix` publishes the
/// coefficients, the temporary mixed row and the normalized row; nine attention
/// activations; the combine), the feed-forward site (`StreamMix`, the router,
/// fourteen expert activations, the combine), then collapse, final
/// normalization and the LM head. Every activation owns exactly one allocation.
fn allocations_per_publication() -> Vec<u64> {
    let mut counts = vec![1];
    for _ in 0..2 {
        counts.extend([1; 3]);
        counts.extend([1; 9]);
        counts.push(1);
        counts.extend([1; 3]);
        counts.push(1);
        counts.extend([1; 12]);
        counts.push(1);
    }
    counts.extend([1, 1, 1]);
    counts
}

fn activation_serials(events: &[atlas_backend_cpu::DeviceMemoryEvent]) -> Vec<AllocationSerial> {
    let populated: BTreeSet<_> = events
        .iter()
        .filter(|event| event.operation() == DeviceMemoryOperation::PopulateFromHost)
        .filter_map(|event| event.allocation())
        .collect();
    events
        .iter()
        .filter(|event| event.operation() == DeviceMemoryOperation::Allocate)
        .filter_map(|event| event.allocation())
        .filter(|serial| !populated.contains(serial))
        .collect()
}

fn owners(
    events: &[atlas_backend_cpu::DeviceMemoryEvent],
    counts: &[u64],
) -> BTreeMap<AllocationSerial, u64> {
    let serials = activation_serials(events);
    let mut map = BTreeMap::new();
    let mut cursor = 0;
    for (index, count) in counts.iter().enumerate() {
        for _ in 0..*count {
            if let Some(serial) = serials.get(cursor) {
                map.insert(*serial, index as u64 + 1);
            }
            cursor += 1;
        }
    }
    map
}

#[test]
fn the_hyper_connection_forward_has_the_documented_publication_count() {
    let counts = allocations_per_publication();
    assert_eq!(counts.len(), 64);
    let (_directory, mut runtime) = fixture(ReferenceFaultPlan::new());
    let probe = runtime.device_memory.probe();
    let outcome = ok(runtime.execute_single_token_forward(context()));
    assert_eq!(outcome.logits().value(), 64);
    let events = ok(probe.events());
    assert_eq!(
        activation_serials(&events).len() as u64,
        counts.iter().sum::<u64>()
    );
    let releases = events
        .iter()
        .filter(|event| event.operation() == DeviceMemoryOperation::Release)
        .count() as u64;
    assert_eq!(releases, counts.iter().sum::<u64>() - 1);
}

#[test]
fn every_hyper_connection_activation_commit_failure_leaves_no_output() {
    let counts = allocations_per_publication();
    for successful_commits in 0..64_u64 {
        let (_directory, mut runtime) = fixture(ReferenceFaultPlan::new());
        let probe = runtime.device_memory.probe();
        runtime
            .activation_store
            .fail_commit_after_for_test(successful_commits);
        let error = runtime
            .execute_single_token_forward(context())
            .expect_err("injected commit failure");
        assert!(
            matches!(error, RuntimeError::ActivationStore {
                activation,
                source: ActivationStoreError::AccountingOverflow,
            } if activation.value() == successful_commits + 1),
            "commit {successful_commits}: {error:?}"
        );
        assert_eq!(runtime.activation_store.resident_bytes(), 0);
        assert_eq!(runtime.activation_store.reserved_bytes(), 0);
        assert_eq!(runtime.activation_store.quarantined_bytes(), 0);
        let events = ok(probe.events());
        let releases: Vec<_> = events
            .iter()
            .filter(|event| event.operation() == DeviceMemoryOperation::Release)
            .collect();
        assert_eq!(
            releases.len() as u64,
            counts[..=successful_commits as usize].iter().sum::<u64>(),
            "commit {successful_commits}: exactly one release per allocated activation"
        );
        assert!(
            releases
                .iter()
                .all(|event| event.release_kind() == Some(ReleaseKind::Explicit)
                    && event.outcome() == DeviceMemoryOutcome::Completed)
        );
        let unique: BTreeSet<_> = releases
            .iter()
            .map(|event| event.allocation().expect("released allocation"))
            .collect();
        assert_eq!(unique.len(), releases.len(), "no allocation released twice");
        let activation: BTreeSet<_> = activation_serials(&events).into_iter().collect();
        assert!(unique.is_subset(&activation));
    }
}

fn release_failures(error: &RuntimeError, found: &mut Vec<(u64, u64, u64)>) {
    match error {
        RuntimeError::ActivationRelease {
            activation,
            additional_failures,
            source: atlas_backend::BackendError::ReferenceMemoryFault { call, .. },
        } => found.push((activation.value(), *additional_failures as u64, *call)),
        RuntimeError::ForwardCleanup { primary, secondary } => {
            release_failures(primary, found);
            release_failures(secondary, found);
        }
        RuntimeError::ActivationCleanup {
            primary,
            release,
            additional_release_failures,
            ..
        } => {
            release_failures(primary, found);
            if let Some(atlas_backend::BackendError::ReferenceMemoryFault { call, .. }) =
                release.as_deref()
            {
                found.push((0, *additional_release_failures as u64, *call));
            }
        }
        _ => {}
    }
}

#[test]
fn every_hyper_connection_release_failure_quarantines_exactly_the_failed_bytes() {
    let counts = allocations_per_publication();
    let (_directory, mut baseline) = fixture(ReferenceFaultPlan::new());
    let probe = baseline.device_memory.probe();
    ok(baseline.execute_single_token_forward(context()));
    let baseline_events = ok(probe.events());
    let owner_of = owners(&baseline_events, &counts);
    let baseline_releases: Vec<_> = baseline_events
        .iter()
        .filter(|event| event.operation() == DeviceMemoryOperation::Release)
        .collect();
    let total = baseline_releases.len() as u64;
    assert_eq!(total, counts.iter().sum::<u64>() - 1);
    for call in 1..=total {
        let expected = baseline_releases[call as usize - 1];
        let expected_activation = owner_of[&expected.allocation().expect("serial")];
        let expected_bytes = expected.byte_len();
        let (_directory, mut runtime) =
            fixture(ReferenceFaultPlan::new().fail_release_on_call(call));
        let probe = runtime.device_memory.probe();
        let error = runtime
            .execute_single_token_forward(context())
            .expect_err("injected release failure");
        let mut found = Vec::new();
        release_failures(&error, &mut found);
        assert_eq!(
            found.len(),
            1,
            "call {call}: exactly the injected release failure, none fabricated or dropped: {error:?}"
        );
        let (activation, _, reported_call) = found[0];
        assert_eq!(reported_call, call);
        if activation != 0 {
            assert_eq!(activation, expected_activation, "call {call}");
        }
        assert_eq!(runtime.activation_store.resident_bytes(), 0, "call {call}");
        assert_eq!(runtime.activation_store.reserved_bytes(), 0, "call {call}");
        assert_eq!(
            runtime.activation_store.quarantined_bytes(),
            expected_bytes,
            "call {call}: the uncertain allocation stays withheld permanently"
        );
        let events = ok(probe.events());
        let explicit: Vec<_> = events
            .iter()
            .filter(|event| {
                event.operation() == DeviceMemoryOperation::Release
                    && event.release_kind() != Some(ReleaseKind::DropFallback)
            })
            .collect();
        let unique: BTreeSet<_> = explicit
            .iter()
            .map(|event| event.allocation().expect("serial"))
            .collect();
        assert_eq!(unique.len(), explicit.len(), "one explicit release each");
        let failed: Vec<_> = explicit
            .iter()
            .filter(|event| event.outcome() == DeviceMemoryOutcome::Failed)
            .collect();
        assert_eq!(failed.len(), 1, "call {call}");
        assert_eq!(failed[0].allocation(), expected.allocation());
        let fallbacks = events
            .iter()
            .filter(|event| {
                event.operation() == DeviceMemoryOperation::Release
                    && event.release_kind() == Some(ReleaseKind::DropFallback)
            })
            .count();
        assert!(fallbacks <= 1, "call {call}");
    }
}

#[test]
fn a_commit_failure_with_a_failing_cleanup_release_preserves_both_errors() {
    let (_directory, mut runtime) = fixture(ReferenceFaultPlan::new().fail_release_on_call(1));
    runtime.activation_store.fail_commit_after_for_test(2);
    let error = runtime
        .execute_single_token_forward(context())
        .expect_err("commit then cleanup failure");
    let mut found = Vec::new();
    release_failures(&error, &mut found);
    assert_eq!(found.len(), 1, "{error:?}");
    let mut saw_commit_failure = false;
    let mut stack = vec![&error];
    while let Some(current) = stack.pop() {
        match current {
            RuntimeError::ActivationStore {
                source: ActivationStoreError::AccountingOverflow,
                ..
            } => saw_commit_failure = true,
            RuntimeError::ForwardCleanup { primary, secondary } => {
                stack.push(primary);
                stack.push(secondary);
            }
            RuntimeError::ActivationCleanup { primary, .. } => stack.push(primary),
            _ => {}
        }
    }
    assert!(
        saw_commit_failure,
        "the primary commit failure survives: {error:?}"
    );
    assert_eq!(runtime.activation_store.reserved_bytes(), 0);
    assert_eq!(runtime.activation_store.resident_bytes(), 0);
    assert!(runtime.activation_store.quarantined_bytes() > 0);
    let _ = fs::metadata(".");
}

#[test]
fn hyper_connection_backend_execute_and_synchronize_faults_leave_nothing_behind() {
    use atlas_backend::{
        BackendError, DeviceMemoryOperation, NumericalExecutionOperation as Stage,
        NumericalPrimitive as Primitive,
    };
    let timeline = {
        let (_directory, mut clean) = fixture(ReferenceFaultPlan::new());
        ok(clean.execute_single_token_forward(context()));
        ok(clean.device_memory().probe().timeline())
    };
    for primitive in [
        Primitive::HyperConnectionCoefficients,
        Primitive::HyperConnectionMix,
        Primitive::HyperConnectionPost,
        Primitive::HyperConnectionHead,
    ] {
        for stage in [Stage::Execute, Stage::Synchronize] {
            for call in [1_u64, 2] {
                if primitive == Primitive::HyperConnectionHead && call == 2 {
                    continue;
                }
                let wait = crate::runtime::tests::wait_after_launch(&timeline, primitive, call);
                let faults = if stage == Stage::Execute {
                    ReferenceFaultPlan::new().fail_numerical_on_call(primitive, call)
                } else {
                    ReferenceFaultPlan::new().fail_wait_on_call(wait)
                };
                let (_directory, mut runtime) = fixture(faults);
                let error = runtime
                    .execute_single_token_forward(context())
                    .expect_err("injected backend fault");
                let matched = match &error {
                    RuntimeError::StreamBackend {
                        phase,
                        source:
                            BackendError::ReferenceNumericalFault {
                                primitive: failed,
                                call: failed_call,
                                ..
                            },
                        ..
                    } => {
                        stage == Stage::Execute
                            && *phase == stage
                            && *failed == primitive
                            && *failed_call == call
                    }
                    RuntimeError::StreamBackend {
                        phase,
                        source:
                            BackendError::ReferenceMemoryFault {
                                operation: DeviceMemoryOperation::Synchronize,
                                call: failed_call,
                            },
                        ..
                    } => stage == Stage::Synchronize && *phase == stage && *failed_call == wait,
                    _ => false,
                };
                assert!(matched, "{primitive:?} {stage:?} call {call}: {error:?}");
                assert_eq!(runtime.activation_store.resident_bytes(), 0);
                assert_eq!(runtime.activation_store.reserved_bytes(), 0);
                assert_eq!(runtime.activation_store.quarantined_bytes(), 0);
            }
        }
    }
}

const STREAMS_BYTES: u64 = 64;
const ROW_BYTES: u64 = 32;

struct MixCase {
    runtime: Runtime<ReferenceDeviceMemory>,
    probe: atlas_backend_cpu::ReferenceMemoryProbe,
    streams: ActivationId,
    result: Result<SchedulerActionOutcome, RuntimeError>,
    _directory: tempfile::TempDir,
}

fn run_stream_mix(faults: ReferenceFaultPlan, commit_after: Option<u64>) -> MixCase {
    let (directory, mut runtime) = fixture(faults);
    let execution = context();
    let mut streams = None;
    for action in ok(runtime.next_actions(0, Some(OperationInput::Token { execution }), None)) {
        match action {
            SchedulerAction::Execute { .. } => {
                match ok(runtime.execute_embedding_scheduler_action(action)) {
                    SchedulerActionOutcome::Executed { activation, .. } => {
                        streams = Some(activation);
                    }
                    other => panic!("embedding outcome {other:?}"),
                }
            }
            other => {
                ok(runtime.execute_scheduler_action(other));
            }
        }
    }
    let streams = streams.expect("embedding streams");
    let input = OperationInput::Activation {
        execution,
        activation: streams,
    };
    let mut execute = None;
    for action in ok(runtime.next_actions(1, Some(input), None)) {
        match action {
            SchedulerAction::Execute { .. } => execute = Some(action),
            other => {
                ok(runtime.execute_scheduler_action(other));
            }
        }
    }
    let probe = runtime.device_memory.probe();
    if let Some(after) = commit_after {
        runtime.activation_store.fail_commit_after_for_test(after);
    }
    let result = runtime.execute_stream_scheduler_action(execute.expect("execute action"));
    MixCase {
        runtime,
        probe,
        streams,
        result,
        _directory: directory,
    }
}

fn clean_stream_mix_timeline() -> Vec<atlas_backend_cpu::ReferenceEvent> {
    let case = run_stream_mix(ReferenceFaultPlan::new(), None);
    assert!(case.result.is_ok());
    ok(case.probe.timeline())
}

fn release_counts(case: &MixCase) -> (usize, usize) {
    let events = ok(case.probe.events());
    let releases: Vec<_> = events
        .iter()
        .filter(|event| {
            event.operation() == DeviceMemoryOperation::Release
                && event.release_kind() != Some(ReleaseKind::DropFallback)
        })
        .collect();
    let unique: BTreeSet<_> = releases
        .iter()
        .map(|event| event.allocation().expect("serial"))
        .collect();
    assert_eq!(unique.len(), releases.len(), "one explicit release each");
    let failed = releases
        .iter()
        .filter(|event| event.outcome() == DeviceMemoryOutcome::Failed)
        .count();
    (releases.len() - failed, failed)
}

fn assert_only_streams_remain(case: &mut MixCase, quarantined: u64) {
    assert_eq!(
        case.runtime.activation_store.resident_bytes(),
        STREAMS_BYTES
    );
    assert_eq!(case.runtime.activation_store.reserved_bytes(), 0);
    assert_eq!(
        case.runtime.activation_store.quarantined_bytes(),
        quarantined
    );
    assert!(
        case.runtime
            .activation_store
            .activation(case.streams)
            .is_some()
    );
    ok(case.runtime.evict_activation(case.streams));
    assert_eq!(case.runtime.activation_store.resident_bytes(), 0);
}

fn activation_id(case: &MixCase, offset: u64) -> u64 {
    case.streams.value() + offset
}

#[test]
fn a_successful_stream_mix_publishes_coefficients_and_the_normalized_row_only() {
    let mut case = run_stream_mix(ReferenceFaultPlan::new(), None);
    let (mixed, coefficients) = match &case.result {
        Ok(SchedulerActionOutcome::StreamMixed {
            mixed,
            coefficients,
            ..
        }) => (*mixed, *coefficients),
        other => panic!("{other:?}"),
    };
    assert_eq!(coefficients.value(), activation_id(&case, 1));
    assert_eq!(mixed.value(), activation_id(&case, 3));
    assert_eq!(
        case.runtime.activation_store.resident_bytes(),
        STREAMS_BYTES + 2 * ROW_BYTES
    );
    assert_eq!(release_counts(&case), (1, 0));
    assert!(
        case.runtime
            .activation_store
            .activation(ActivationId::new(activation_id(&case, 2)))
            .is_none()
    );
    let activation = case
        .runtime
        .activation_store
        .activation(coefficients)
        .expect("coefficients");
    assert_eq!(activation.byte_len(), 32);
    assert_eq!(activation.allocations().len(), 1);
    for id in [mixed, coefficients, case.streams] {
        ok(case.runtime.evict_activation(id));
    }
}

#[test]
fn step_two_failures_roll_back_the_coefficients() {
    use atlas_backend::{NumericalExecutionOperation as Stage, NumericalPrimitive as Primitive};
    let timeline = clean_stream_mix_timeline();
    for stage in [Stage::Execute, Stage::Synchronize] {
        let faults = if stage == Stage::Execute {
            ReferenceFaultPlan::new().fail_numerical_on_call(Primitive::HyperConnectionMix, 1)
        } else {
            ReferenceFaultPlan::new().fail_wait_on_call(crate::runtime::tests::wait_after_launch(
                &timeline,
                Primitive::HyperConnectionMix,
                1,
            ))
        };
        let mut case = run_stream_mix(faults, None);
        assert!(
            matches!(&case.result, Err(RuntimeError::StreamBackend { phase, .. }) if *phase == stage),
            "{stage:?}: {:?}",
            case.result
        );
        assert_eq!(release_counts(&case), (2, 0), "{stage:?}");
        assert_only_streams_remain(&mut case, 0);
    }
    let mut case = run_stream_mix(ReferenceFaultPlan::new(), Some(1));
    let failing = activation_id(&case, 2);
    assert!(
        matches!(&case.result, Err(RuntimeError::ActivationStore {
            activation,
            source: ActivationStoreError::AccountingOverflow,
        }) if activation.value() == failing),
        "{:?}",
        case.result
    );
    assert_eq!(release_counts(&case), (2, 0));
    assert_only_streams_remain(&mut case, 0);
}

#[test]
fn step_three_failures_roll_back_the_temporary_row_and_the_coefficients() {
    use atlas_backend::{NumericalExecutionOperation as Stage, NumericalPrimitive as Primitive};
    let timeline = clean_stream_mix_timeline();
    for stage in [Stage::Execute, Stage::Synchronize] {
        let faults = if stage == Stage::Execute {
            ReferenceFaultPlan::new().fail_numerical_on_call(Primitive::RmsNormalization, 1)
        } else {
            ReferenceFaultPlan::new().fail_wait_on_call(crate::runtime::tests::wait_after_launch(
                &timeline,
                Primitive::RmsNormalization,
                1,
            ))
        };
        let mut case = run_stream_mix(faults, None);
        assert!(
            matches!(&case.result, Err(RuntimeError::StreamBackend { phase, .. }) if *phase == stage),
            "{stage:?}: {:?}",
            case.result
        );
        assert_eq!(release_counts(&case), (3, 0), "{stage:?}");
        assert_only_streams_remain(&mut case, 0);
    }
}

#[test]
fn a_failed_temporary_row_retirement_quarantines_it_and_rolls_back_the_rest() {
    let mut case = run_stream_mix(ReferenceFaultPlan::new().fail_release_on_call(1), None);
    let temporary = activation_id(&case, 2);
    match &case.result {
        Err(RuntimeError::ActivationRelease {
            activation,
            additional_failures: 0,
            source: atlas_backend::BackendError::ReferenceMemoryFault { call: 1, .. },
        }) => assert_eq!(activation.value(), temporary),
        other => panic!("{other:?}"),
    }
    assert_eq!(release_counts(&case), (2, 1));
    assert_only_streams_remain(&mut case, ROW_BYTES);
}

#[test]
fn a_normalized_row_commit_failure_rolls_back_the_coefficients() {
    let mut case = run_stream_mix(ReferenceFaultPlan::new(), Some(2));
    let failing = activation_id(&case, 3);
    assert!(
        matches!(&case.result, Err(RuntimeError::ActivationStore {
            activation,
            source: ActivationStoreError::AccountingOverflow,
        }) if activation.value() == failing),
        "{:?}",
        case.result
    );
    assert_eq!(release_counts(&case), (3, 0));
    assert_only_streams_remain(&mut case, 0);
}

#[test]
fn rollback_preserves_primary_and_secondary_errors_and_quarantines_uncertain_releases() {
    let mut case = run_stream_mix(ReferenceFaultPlan::new().fail_release_on_call(2), Some(2));
    match &case.result {
        Err(RuntimeError::ActivationCleanup {
            primary,
            release: Some(release),
            additional_release_failures: 0,
            ..
        }) => {
            assert!(matches!(
                **primary,
                RuntimeError::ActivationStore {
                    source: ActivationStoreError::AccountingOverflow,
                    ..
                }
            ));
            assert!(matches!(
                **release,
                atlas_backend::BackendError::ReferenceMemoryFault { call: 2, .. }
            ));
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(release_counts(&case), (2, 1));
    assert_only_streams_remain(&mut case, ROW_BYTES);

    let mut case = run_stream_mix(ReferenceFaultPlan::new().fail_release_on_call(3), Some(2));
    let coefficients = activation_id(&case, 1);
    match &case.result {
        Err(RuntimeError::ForwardCleanup { primary, secondary }) => {
            assert!(matches!(
                **primary,
                RuntimeError::ActivationStore {
                    source: ActivationStoreError::AccountingOverflow,
                    ..
                }
            ));
            assert!(matches!(
                &**secondary,
                RuntimeError::ActivationRelease { activation, source: atlas_backend::BackendError::ReferenceMemoryFault { call: 3, .. }, .. }
                    if activation.value() == coefficients
            ));
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(release_counts(&case), (2, 1));
    assert_only_streams_remain(&mut case, ROW_BYTES);

    use atlas_backend::NumericalPrimitive as Primitive;
    let faults = ReferenceFaultPlan::new()
        .fail_numerical_on_call(Primitive::HyperConnectionMix, 1)
        .fail_release_on_call(2);
    let mut case = run_stream_mix(faults, None);
    match &case.result {
        Err(RuntimeError::ForwardCleanup { primary, secondary }) => {
            assert!(matches!(**primary, RuntimeError::StreamBackend { .. }));
            assert!(matches!(
                **secondary,
                RuntimeError::ActivationRelease { .. }
            ));
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(release_counts(&case), (1, 1));
    assert_only_streams_remain(&mut case, ROW_BYTES);
}

//! Every backend call of a prompt with grouped experts fails once: a typed
//! error comes back, nothing is left behind, and the next request gives the
//! results of a fresh runtime.

use std::collections::BTreeMap;

use atlas_backend::{DeviceMemoryOperation, NumericalExecutionOperation, NumericalPrimitive};
use atlas_backend_cpu::{ReferenceDeviceMemory, ReferenceFaultPlan, ReferenceOperation};
use atlas_core::{ExecutionTraceId, TokenId};
use atlas_testkit::ok;

use super::grouped_tests::{AMPLE, DEFERRED, Rt, answer};
use super::*;
use crate::runtime::weight_eviction::kept_tests::{Tiny, choosing_rows, kept_now};
use crate::{GenerationError, GenerationRequest, StageSynchronization, WeightEvictionPolicy};

const LENGTH: u64 = 14;
const LANES: usize = 6;

const EXPERTS_DEFERRED: StageSynchronization = StageSynchronization::Deferred {
    experts: true,
    rest: false,
};

fn open(tiny: &Tiny, faults: ReferenceFaultPlan, synchronization: StageSynchronization) -> Rt {
    open_in(tiny, 1 << 24, faults, synchronization)
}

fn open_in(
    tiny: &Tiny,
    activations: u64,
    faults: ReferenceFaultPlan,
    synchronization: StageSynchronization,
) -> Rt {
    let backend = ReferenceDeviceMemory::with_reported_capacity_and_fault_plan(1 << 28, faults);
    let policy = WeightEvictionPolicy::DecayedFrequency;
    tiny.open_on(backend, [AMPLE, AMPLE], activations, policy)
        .with_prompt_lanes(LANES)
        .with_grouped_prompt_rows(2)
        .with_stage_synchronization(synchronization)
}

fn request() -> GenerationRequest {
    let prompt = (0..LENGTH).map(|at| TokenId::new((at * 5 + 1) % 16));
    GenerationRequest::from_prompt(ExecutionTraceId::new(9), prompt.collect(), 1)
}

/// The calls that can fail and how often a clean run makes each of them.
fn calls(runtime: &Rt) -> BTreeMap<String, (ReferenceOperation, u64)> {
    let mut calls = BTreeMap::new();
    for event in ok(runtime.device_memory().probe().timeline()) {
        let operation = event.operation();
        let counted = match operation {
            ReferenceOperation::Numerical { operation, .. } => {
                operation == NumericalExecutionOperation::Execute
            }
            ReferenceOperation::Memory(operation) => matches!(
                operation,
                DeviceMemoryOperation::Allocate | DeviceMemoryOperation::Synchronize
            ),
            _ => false,
        };
        if counted {
            let entry = calls.entry(format!("{operation:?}"));
            entry.or_insert((operation, 0)).1 += 1;
        }
    }
    calls
}

/// Weight groups whose transfer to the device failed.
fn device_failures(runtime: &Rt) -> usize {
    let groups = runtime.plan().weight_groups();
    groups
        .filter(|group| {
            let state = runtime.residency_state(group.id());
            state.is_some_and(|state| matches!(state.device(), TierState::Failed(_)))
        })
        .count()
}

fn failing(operation: ReferenceOperation, call: u64) -> ReferenceFaultPlan {
    let plan = ReferenceFaultPlan::new();
    match operation {
        ReferenceOperation::Numerical { primitive, .. } => {
            plan.fail_numerical_on_call(primitive, call)
        }
        ReferenceOperation::Memory(DeviceMemoryOperation::Allocate) => {
            plan.fail_allocate_on_call(call)
        }
        ReferenceOperation::Memory(DeviceMemoryOperation::Synchronize) => {
            plan.fail_wait_on_call(call)
        }
        other => panic!("{other:?} is not failed here"),
    }
}

/// Fails calls of every kind, early to late in the prompt: `each` of five
/// places per kind, model and way of waiting, another first one every time.
fn fail_calls(each: usize) {
    let mut turn = 0;
    for tiny in Tiny::all() {
        for synchronization in [StageSynchronization::PerStage, EXPERTS_DEFERRED, DEFERRED] {
            let mut clean = open(&tiny, ReferenceFaultPlan::new(), synchronization);
            ok(clean.generate(request()));
            assert!(clean.stage_sync.grouped_slices.contains(&LANES));
            let expected = answer(&mut clean, LENGTH);
            let mut probe = open(&tiny, ReferenceFaultPlan::new(), synchronization);
            ok(probe.generate(request()));
            let calls = calls(&probe);
            assert!(calls.len() > 5, "{:?}", calls.keys());
            let (mut compared, mut lost) = (0, 0);
            for (name, (operation, count)) in calls {
                turn += 1;
                for place in 0..each {
                    let share = [1, 3, 5, 7, 9][(turn + place) % 5];
                    let call = (count * share / 10).max(1);
                    let label = format!("{}: {name} {call} of {count}", tiny.name());
                    let mut runtime = open(&tiny, failing(operation, call), synchronization);
                    match runtime.generate(request()) {
                        Ok(_) => panic!("{label} did not fail"),
                        Err(error) => assert!(
                            format!("{error:?}").contains("Reference"),
                            "{label}: {error:?}"
                        ),
                    }
                    let store = runtime.activation_store();
                    assert_eq!(store.resident_bytes(), 0, "{label}");
                    assert_eq!(store.reserved_bytes(), 0, "{label}");
                    assert_eq!(store.quarantined_bytes(), 0, "{label}");
                    assert_eq!(store.retiring_bytes(), 0, "{label}");
                    assert_eq!(kept_now(&runtime), 0, "{label}");
                    assert!(!runtime.token_deferral_open(), "{label}");
                    assert!(!runtime.defers_expert_wait(0), "{label}");
                    // A group whose transfer to the device failed stays
                    // failed, with grouped rows and without.
                    if device_failures(&runtime) > 0 {
                        lost += 1;
                        continue;
                    }
                    compared += 1;
                    assert_eq!(answer(&mut runtime, LENGTH), expected, "{label}");
                }
            }
            assert!(compared > 2 * lost, "{compared} compared, {lost} lost");
        }
    }
}

#[test]
fn a_failed_call_leaves_nothing_behind_and_the_next_request_is_right() {
    fail_calls(1);
}

#[test]
#[ignore = "every place of the test above, minutes in a debug build"]
fn a_failed_call_at_every_place_leaves_nothing_behind() {
    fail_calls(5);
}

/// The position a failed request names, `None` if it failed before the prompt.
fn failed_position(runtime: &mut Rt) -> Option<u64> {
    match runtime.generate(request()) {
        Err(RuntimeError::Generation(error)) => match *error {
            GenerationError::StepFailed { position, .. } => Some(position),
            GenerationError::CacheCreation { .. } => None,
            other => panic!("{other:?}"),
        },
        other => panic!("{other:?}"),
    }
}

/// What the model chose, from a run that walks row after row.
fn chosen(tiny: &Tiny) -> Vec<(WeightGroupId, Vec<u64>)> {
    let mut single = open(tiny, ReferenceFaultPlan::new(), DEFERRED).with_prompt_lanes(1);
    ok(single.generate(request()));
    assert!(single.stage_sync.grouped_slices.is_empty());
    let chosen = choosing_rows(&single, LANES);
    assert!(chosen.iter().any(|(_, rows)| rows[0] != 0), "{chosen:?}");
    assert!(chosen.iter().any(|(_, rows)| rows.len() > 1), "{chosen:?}");
    chosen
}

/// A failed product names the first row of its slice that chose the expert,
/// and nothing of the slices before it is left.
#[test]
fn an_error_names_the_first_row_of_its_expert() {
    let tiny = &Tiny::all()[1];
    let chosen = chosen(tiny);
    let slice_in = |bytes: u64| {
        let mut runtime = open_in(tiny, bytes, ReferenceFaultPlan::new(), DEFERRED);
        match runtime.generate(request()) {
            // Two unequal slices show that all positions joined.
            Ok(_) => match runtime.stage_sync.grouped_slices[..] {
                [LANES, ..] => Some(LANES),
                [rows, rest, ..] if rows != rest && rows + rest == LANES => Some(rows),
                _ => None,
            },
            Err(_) => None,
        }
    };
    let sliced = (0..800)
        .map(|step| (1 << 13) + step * 64)
        .find(|&bytes| slice_in(bytes).is_some_and(|rows| rows < LANES));
    let sliced = match sliced {
        Some(value) => value,
        None => panic!("no store size makes slices"),
    };
    for bytes in [1 << 24, sliced] {
        let slice = match slice_in(bytes) {
            Some(value) => value as u64,
            None => panic!("{bytes} bytes: nothing was grouped"),
        };
        // The reference backend multiplies row by row: three products per row.
        let mut expected = Vec::new();
        for start in (0..LANES as u64).step_by(slice as usize) {
            for (_, rows) in &chosen {
                let within = |row: &&u64| (start..start + slice).contains(*row);
                let rows: Vec<u64> = rows.iter().filter(within).copied().collect();
                if let Some(&first) = rows.first() {
                    expected.extend(vec![first; 3 * rows.len()]);
                }
            }
        }
        for (call, &expected) in (1..).zip(&expected) {
            let primitive = NumericalPrimitive::PackedF4;
            let faults = ReferenceFaultPlan::new().fail_numerical_on_call(primitive, call);
            let mut runtime = open_in(tiny, bytes, faults, DEFERRED);
            let position = failed_position(&mut runtime);
            assert_eq!(
                position,
                Some(expected),
                "{bytes} bytes, call {call}: {chosen:?}"
            );
            let store = runtime.activation_store();
            assert_eq!(store.resident_bytes(), 0, "{bytes} bytes, call {call}");
        }
    }
}

/// So does an expert that cannot be brought to the device.
#[test]
fn a_failed_load_names_the_first_row_of_its_expert() {
    let tiny = &Tiny::all()[1];
    let chosen = chosen(tiny);
    let mut seen = std::collections::BTreeSet::new();
    for call in 1..=300 {
        let faults = ReferenceFaultPlan::new().fail_allocate_on_call(call);
        let mut runtime = open(tiny, faults, DEFERRED);
        let position = failed_position(&mut runtime);
        for (group, rows) in &chosen {
            let state = runtime.residency_state(*group);
            if state.is_some_and(|state| matches!(state.device(), TierState::Failed(_))) {
                assert_eq!(position, Some(rows[0]), "{chosen:?}");
                seen.insert(*group);
            }
        }
        if seen.len() == chosen.len() {
            return;
        }
    }
    panic!("only {seen:?} of {chosen:?} failed");
}

use super::*;
use crate::*;
use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_core::*;
use {atlas_backend::*, atlas_backend_cpu::*};
mod fixtures {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/runtime/support/routing.rs"
    ));
}
use fixtures::*;
#[test]
fn score_commit_failure_never_publishes_a_decision_or_leaves_a_score_activation() {
    let (_d, mut r, input) = fixture(68, ReferenceFaultPlan::new());
    r.activation_store.fail_next_commit_for_test();
    let mut token = TokenExecution::new(context(1));
    assert!(matches!(
        token.route_and_prepare(&mut r, 1, 2, input),
        Err(RuntimeError::ActivationStore {
            source: ActivationStoreError::AccountingOverflow,
            ..
        })
    ));
    let summary = token.finish();
    assert_eq!(summary.selected_expert_count, 0);
    assert_eq!(summary.cleanup, CleanupStatus::Released);
    input_preserved(&r, input);
}
#[test]
fn primary_readback_and_secondary_release_errors_survive_permanent_quarantine() {
    let (_d, mut r, input) = fixture(
        68,
        ReferenceFaultPlan::new()
            .fail_router_readback_on_call(1)
            .fail_release_on_call(1),
    );
    warm(&mut r, 2, true);
    let mut token = TokenExecution::new(context(1));
    assert!(
        matches!(token.route_and_prepare(&mut r,1,2,input),Err(RuntimeError::RoutingCleanup{primary,secondary})if matches!(*primary,RuntimeError::RouterReadback{source:BackendError::ReferenceRouterReadbackFault{..},..})&&matches!(*secondary,RuntimeError::ActivationRelease{source:BackendError::ReferenceMemoryFault{operation:DeviceMemoryOperation::Release,..},..}))
    );
    let summary = token.finish();
    assert_eq!(summary.quarantined_bytes, 12);
    assert_eq!(summary.cleanup, CleanupStatus::Quarantined);
    assert_eq!(r.activation_store.quarantined_bytes(), 12);
    input_preserved(&r, input);
    let before = ok(r.device_memory.probe().timeline()).len();
    let mut next = TokenExecution::new(context(2));
    assert!(matches!(
        next.route_and_prepare(&mut r, 1, 2, input),
        Err(RuntimeError::InsufficientActivationCapacity {
            required: 12,
            available: 0
        })
    ));
    assert!(next.finish().failed);
    assert_eq!(ok(r.device_memory.probe().timeline()).len(), before);
}

mod scored_fixtures {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/runtime/support/scored_routing.rs"
    ));
}
use scored_fixtures::*;

const CAPACITY: u64 = 160;

fn timeline_len(s: &Scored) -> usize {
    ok(s.runtime.device_memory.probe().timeline()).len()
}
fn nothing_retained_but_the_input(s: &Scored) {
    assert_eq!(s.runtime.activation_store.resident_bytes(), 8);
    assert_eq!(s.runtime.activation_store.reserved_bytes(), 0);
    assert_eq!(s.runtime.activation_store.quarantined_bytes(), 0);
}
fn selection_facts(s: &Scored, role: TensorRole) -> (TensorId, StoredDType, u64) {
    match s
        .runtime
        .weights
        .expected_groups
        .get(&s.router_group)
        .and_then(|g| g.tensors.iter().find(|t| t.role == role))
    {
        Some(t) => (t.id, t.stored_dtype, t.byte_len),
        None => panic!("no selection tensor"),
    }
}
fn tamper(s: &mut Scored, role: TensorRole, dtype: Option<StoredDType>, len: Option<u64>) {
    let group = s.router_group;
    match s.runtime.weights.expected_groups.get_mut(&group) {
        Some(g) => {
            for t in g.tensors.iter_mut().filter(|t| t.role == role) {
                if let Some(dtype) = dtype {
                    t.stored_dtype = dtype;
                }
                if let Some(len) = len {
                    t.byte_len = len;
                }
            }
        }
        None => panic!("no router group"),
    }
}
fn execute_action(s: &Scored, token: u64) -> SchedulerAction {
    SchedulerAction::Execute {
        operation_index: 1,
        input: OperationInput::Activation {
            execution: token_context(token),
            activation: s.input,
        },
    }
}
fn route(s: &mut Scored, token: u64) -> Result<RoutingDecision, RuntimeError> {
    TokenExecution::new(token_context(token)).route_and_prepare(&mut s.runtime, 1, 2, s.input)
}
fn picked(d: &RoutingDecision) -> Vec<(u64, usize, u32, u32, u32)> {
    d.selections()
        .map(|e| {
            (
                e.group().value(),
                e.rank(),
                e.raw_score().to_bits(),
                e.selection_key().to_bits(),
                e.normalized_weight().map_or(0, f32::to_bits),
            )
        })
        .collect()
}

#[test]
fn scored_router_ranks_by_the_biased_key_and_weights_the_unbiased_scores() {
    let mut s = scored_fixture(
        Variant::ScoredWithBias,
        CAPACITY,
        ReferenceFaultPlan::new(),
        true,
    );
    let mut token = TokenExecution::new(token_context(0));
    let decision = ok(token.route_and_prepare(&mut s.runtime, 1, 2, s.input));
    let (a, c) = (softplus_sqrt(2.), softplus_sqrt(5.));
    let total = a + c;
    assert_eq!(
        picked(&decision),
        vec![
            (
                2,
                0,
                a.to_bits(),
                (a + 3.).to_bits(),
                ((a / total) * SCALE).to_bits()
            ),
            (
                4,
                1,
                c.to_bits(),
                c.to_bits(),
                ((c / total) * SCALE).to_bits()
            ),
        ]
    );
    assert_eq!(token.finish().selected_expert_count, 2);
    nothing_retained_but_the_input(&s);
}

#[test]
fn hashed_router_follows_the_table_row_of_the_execution_token() {
    let mut s = scored_fixture(Variant::Hashed, CAPACITY, ReferenceFaultPlan::new(), true);
    let (a, b, c) = (softplus_sqrt(2.), softplus_sqrt(1.), softplus_sqrt(5.));
    let d0 = ok(route(&mut s, 0));
    let total = a + c;
    assert_eq!(
        picked(&d0),
        vec![
            (
                2,
                0,
                a.to_bits(),
                a.to_bits(),
                ((a / total) * SCALE).to_bits()
            ),
            (
                4,
                1,
                c.to_bits(),
                c.to_bits(),
                ((c / total) * SCALE).to_bits()
            ),
        ]
    );
    assert!(a < c);
    let d1 = ok(route(&mut s, 1));
    let total = b + c;
    assert_eq!(
        picked(&d1),
        vec![
            (
                3,
                0,
                b.to_bits(),
                b.to_bits(),
                ((b / total) * SCALE).to_bits()
            ),
            (
                4,
                1,
                c.to_bits(),
                c.to_bits(),
                ((c / total) * SCALE).to_bits()
            ),
        ]
    );
    nothing_retained_but_the_input(&s);
}

#[test]
fn bad_hash_tokens_and_rows_fail_before_any_device_work() {
    for (token, expected) in [
        (
            4,
            RoutingError::TokenOutOfVocabulary {
                token: 4,
                vocabulary: VOCABULARY,
            },
        ),
        (
            u64::MAX,
            RoutingError::TokenOutOfVocabulary {
                token: u64::MAX,
                vocabulary: VOCABULARY,
            },
        ),
        (2, RoutingError::HashedDuplicateExpert { candidate: 1 }),
        (3, RoutingError::HashedNegativeExpert { slot: 1, value: -4 }),
    ] {
        let mut s = scored_fixture(Variant::Hashed, CAPACITY, ReferenceFaultPlan::new(), true);
        let before = timeline_len(&s);
        let mut execution = TokenExecution::new(token_context(token));
        let result = execution.route_and_prepare(&mut s.runtime, 1, 2, s.input);
        assert!(
            matches!(&result, Err(RuntimeError::RoutingSelection { operation: 1, source }) if *source == expected),
            "token {token}: {result:?}"
        );
        let summary = execution.finish();
        assert!(summary.failed);
        assert_eq!(summary.selected_expert_count, 0);
        assert_eq!(
            summary.cleanup,
            CleanupStatus::NotNeeded,
            "no score activation may exist"
        );
        assert_eq!(timeline_len(&s), before, "token {token}");
        nothing_retained_but_the_input(&s);
    }
}

#[test]
fn missing_or_malformed_host_selection_data_is_a_typed_error_before_device_work() {
    for variant in [Variant::ScoredWithBias, Variant::Hashed] {
        let mut s = scored_fixture(variant, CAPACITY, ReferenceFaultPlan::new(), true);
        ok(s.runtime.evict_host_group(s.router_group));
        let before = timeline_len(&s);
        let result = s.runtime.execute_router_scheduler_action(
            execute_action(&s, 0),
            &mut RoutingMeasurements::default(),
        );
        assert!(
            matches!(&result, Err(RuntimeError::HostStateNotReady { group, host: TierState::Absent }) if *group == s.router_group),
            "{variant:?}: {result:?}"
        );
        assert_eq!(timeline_len(&s), before);
        nothing_retained_but_the_input(&s);

        let mut s = scored_fixture(variant, CAPACITY, ReferenceFaultPlan::new(), true);
        let role = if variant == Variant::Hashed {
            TensorRole::RouterHashTable
        } else {
            TensorRole::RouterSelectionBias
        };
        let (id, dtype, bytes_len) = selection_facts(&s, role);
        tamper(&mut s, role, Some(StoredDType::U8), None);
        let before = timeline_len(&s);
        let result = s.runtime.execute_router_scheduler_action(
            execute_action(&s, 0),
            &mut RoutingMeasurements::default(),
        );
        assert!(
            matches!(&result, Err(RuntimeError::RouterHostTensorDType { operation: 1, tensor, expected, actual: StoredDType::U8 }) if *tensor == id && *expected == dtype),
            "{variant:?}: {result:?}"
        );
        assert_eq!(timeline_len(&s), before);
        tamper(&mut s, role, Some(dtype), Some(bytes_len + 4));
        let result = s.runtime.execute_router_scheduler_action(
            execute_action(&s, 0),
            &mut RoutingMeasurements::default(),
        );
        assert!(
            matches!(&result, Err(RuntimeError::RouterHostTensorLength { operation: 1, tensor, expected, actual }) if *tensor == id && *expected == bytes_len + 4 && *actual == bytes_len),
            "{variant:?}: {result:?}"
        );
        assert_eq!(timeline_len(&s), before);
        nothing_retained_but_the_input(&s);
    }
}

#[test]
fn a_scored_router_without_bias_needs_no_host_copy() {
    let mut s = scored_fixture(
        Variant::ScoredWithoutBias,
        CAPACITY,
        ReferenceFaultPlan::new(),
        true,
    );
    ok(s.runtime.evict_host_group(s.router_group));
    let decision = ok(s.runtime.execute_router_scheduler_action(
        execute_action(&s, 0),
        &mut RoutingMeasurements::default(),
    ));
    match decision {
        RouterActionOutcome::Routed(d) => {
            assert_eq!(
                d.selected_groups()
                    .map(WeightGroupId::value)
                    .collect::<Vec<_>>(),
                vec![4, 2]
            );
        }
        other => panic!("{other:?}"),
    }
    nothing_retained_but_the_input(&s);
}

#[test]
fn scored_and_hashed_score_lifecycle_survives_commit_readback_and_release_faults() {
    for variant in [Variant::ScoredWithBias, Variant::Hashed] {
        let mut s = scored_fixture(variant, CAPACITY, ReferenceFaultPlan::new(), true);
        s.runtime.activation_store.fail_next_commit_for_test();
        let mut token = TokenExecution::new(token_context(1));
        assert!(matches!(
            token.route_and_prepare(&mut s.runtime, 1, 2, s.input),
            Err(RuntimeError::ActivationStore {
                source: ActivationStoreError::AccountingOverflow,
                ..
            })
        ));
        let summary = token.finish();
        assert_eq!(summary.selected_expert_count, 0);
        assert_eq!(summary.cleanup, CleanupStatus::Released);
        nothing_retained_but_the_input(&s);

        let mut s = scored_fixture(
            variant,
            CAPACITY,
            ReferenceFaultPlan::new()
                .fail_router_readback_on_call(1)
                .fail_release_on_call(1),
            true,
        );
        let mut token = TokenExecution::new(token_context(1));
        let result = token.route_and_prepare(&mut s.runtime, 1, 2, s.input);
        assert!(
            matches!(&result, Err(RuntimeError::RoutingCleanup { primary, secondary })
                if matches!(**primary, RuntimeError::RouterReadback { source: BackendError::ReferenceRouterReadbackFault { .. }, .. })
                    && matches!(**secondary, RuntimeError::ActivationRelease { source: BackendError::ReferenceMemoryFault { operation: DeviceMemoryOperation::Release, .. }, .. })),
            "{variant:?}: {result:?}"
        );
        let summary = token.finish();
        assert_eq!(summary.quarantined_bytes, 12);
        assert_eq!(summary.cleanup, CleanupStatus::Quarantined);
        assert_eq!(s.runtime.activation_store.quarantined_bytes(), 12);
        let before = timeline_len(&s);
        let mut next = TokenExecution::new(token_context(1));
        assert!(matches!(
            next.route_and_prepare(&mut s.runtime, 1, 2, s.input),
            Err(RuntimeError::InsufficientActivationCapacity {
                required: 12,
                available: 0
            })
        ));
        assert!(next.finish().failed);
        assert_eq!(timeline_len(&s), before);
    }
}

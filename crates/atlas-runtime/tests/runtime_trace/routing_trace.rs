use atlas_backend::*;
use atlas_backend_cpu::*;
use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_core::*;
use atlas_runtime::*;
mod fixtures {
    include!("../runtime/support/routing.rs");
}
use crate::TEST_LOCK;
use fixtures::*;
#[derive(Default)]
struct Fields(std::collections::BTreeMap<String, String>);
impl tracing::field::Visit for Fields {
    fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
        self.0.insert(field.name().into(), format!("{value:?}"));
    }
    fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
        self.0.insert(field.name().into(), value.into());
    }
}
type Event = std::collections::BTreeMap<String, String>;
struct Capture(std::sync::Arc<std::sync::Mutex<Vec<Event>>>);
impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for Capture {
    fn on_event(&self, event: &tracing::Event<'_>, _: tracing_subscriber::layer::Context<'_, S>) {
        let mut fields = Fields::default();
        event.record(&mut fields);
        ok(self.0.lock()).push(fields.0);
    }
}
fn capture<T>(body: impl FnOnce() -> T) -> (T, Vec<Event>) {
    use tracing_subscriber::layer::SubscriberExt;
    let sink = std::sync::Arc::new(std::sync::Mutex::new(vec![]));
    let subscriber = tracing_subscriber::registry().with(Capture(std::sync::Arc::clone(&sink)));
    let value = tracing::subscriber::with_default(subscriber, body);
    let events = ok(sink.lock()).clone();
    (value, events)
}
fn field<'a>(event: &'a Event, key: &str) -> &'a str {
    event
        .get(key)
        .map(String::as_str)
        .unwrap_or_else(|| panic!("missing {key}: {event:?}"))
}
fn named<'a>(events: &'a [Event], message: &str) -> Vec<&'a Event> {
    events
        .iter()
        .filter(|e| e.get("message").map(String::as_str) == Some(message))
        .collect()
}
#[test]
fn mixed_tiers_keep_exact_rank_source_bytes_and_token_isolation() {
    let _guard = ok(TEST_LOCK.lock());
    let (_d, mut r, input) = fixture(68, ReferenceFaultPlan::new());
    warm(&mut r, 2, true);
    ok(r.evict_host_group(WeightGroupId::new(2)));
    warm(&mut r, 3, false);
    let mut token = TokenExecution::new(context(1));
    let decision = ok(token.route_and_prepare(&mut r, 1, 2, input));
    assert_eq!(
        decision.selected_groups().collect::<Vec<_>>(),
        vec![
            WeightGroupId::new(4),
            WeightGroupId::new(2),
            WeightGroupId::new(3)
        ]
    );
    assert_eq!(
        decision
            .selections()
            .map(|e| e.raw_score())
            .collect::<Vec<_>>(),
        vec![5., 2., 1.]
    );
    let summary = token.finish();
    assert_eq!(
        (
            summary.selected_expert_count,
            summary.vram_hits,
            summary.ram_hits,
            summary.storage_hits
        ),
        (3, 1, 1, 1)
    );
    assert_eq!((summary.checkpoint_bytes, summary.h2d_bytes), (12, 24));
    assert_eq!(r.activation_store().resident_bytes(), 8);
    assert_eq!(
        r.host_store()
            .group(WeightGroupId::new(2))
            .map(|g| g.byte_len()),
        None
    );
    let mut second = TokenExecution::new(context(2));
    ok(second.route_and_prepare(&mut r, 1, 2, input));
    let s = second.finish();
    assert_eq!(
        (
            s.vram_hits,
            s.ram_hits,
            s.storage_hits,
            s.checkpoint_bytes,
            s.h2d_bytes
        ),
        (3, 0, 0, 0, 0)
    );
    assert_ne!(
        summary.execution.token_position(),
        s.execution.token_position()
    );
}

#[test]
fn exact_tier_events_and_counts_do_not_invent_probabilities_or_expert_execution() {
    let _guard = ok(TEST_LOCK.lock());
    let (_d, mut r, input) = fixture(68, ReferenceFaultPlan::new());
    warm(&mut r, 2, true);
    ok(r.evict_host_group(WeightGroupId::new(2)));
    warm(&mut r, 3, false);
    let (_, events) = capture(|| {
        let mut token = TokenExecution::new(context(1));
        ok(token.route_and_prepare(&mut r, 1, 2, input));
        token.finish()
    });
    assert_eq!(named(&events, "routing operation summary").len(), 1);
    assert_eq!(named(&events, "expert selected").len(), 3);
    let resolutions = named(&events, "selected weight resolution");
    assert_eq!(resolutions.len(), 3);
    assert_eq!(named(&events, "routing prefix finished").len(), 1);
    assert_eq!(named(&events, "token routing summary").len(), 1);
    for (event, (group, rank, score, source, movement, storage, h2d, host)) in
        resolutions.iter().zip([
            (
                "2",
                "1",
                "2.0",
                "DeviceResidentHit",
                "DeviceOnly",
                "0",
                "0",
                "0",
            ),
            (
                "3",
                "2",
                "1.0",
                "HostResidentHit",
                "HostToDevice",
                "0",
                "12",
                "12",
            ),
            (
                "4",
                "0",
                "5.0",
                "StorageLoad",
                "StorageToHostToDevice",
                "12",
                "12",
                "12",
            ),
        ])
    {
        for (key, value) in [
            ("execution_trace_id", "501"),
            ("token_id", "0"),
            ("token_position", "1"),
            ("operation_index", "2"),
            ("routing_operation_index", "1"),
            ("layer", "0"),
            ("group_id", group),
            ("selection_rank", rank),
            ("raw_router_score", score),
            ("initial_source", source),
            ("movement_path", movement),
            ("checkpoint_bytes", storage),
            ("h2d_bytes", h2d),
            ("host_bytes_retained", host),
            ("result", "Ready"),
            ("device_ready", "true"),
            ("expert_execution", "false"),
        ] {
            assert_eq!(field(event, key), value, "{key}");
        }
        assert!(!event.contains_key("probability"));
        assert!(!event.contains_key("normalized_routing_weight"));
    }
    let summary = named(&events, "token routing summary")[0];
    for (key, value) in [
        ("selected_expert_count", "3"),
        ("vram_hit_count", "1"),
        ("ram_hit_count", "1"),
        ("storage_hit_count", "1"),
        ("checkpoint_bytes", "12"),
        ("h2d_bytes", "24"),
        ("score_readback_bytes", "12"),
        ("failed", "false"),
    ] {
        assert_eq!(field(summary, key), value, "{key}");
    }
    for event in &events {
        for key in event.keys() {
            assert!(
                ![
                    "checkpoint_path",
                    "prompt",
                    "tensor_contents",
                    "native_pointer"
                ]
                .contains(&key.as_str())
            );
        }
    }
    input_preserved(&r, input);
}

#[test]
fn capacity_refusal_reports_real_read_bytes_and_unattempted_remaining_groups() {
    let _guard = ok(TEST_LOCK.lock());
    let (_d, mut r, input) = fixture(55, ReferenceFaultPlan::new());
    warm(&mut r, 2, true);
    warm(&mut r, 3, false);
    let ((result, summary), events) = capture(|| {
        let mut token = TokenExecution::new(context(1));
        let result = token.route_and_prepare(&mut r, 1, 2, input);
        (result, token.finish())
    });
    assert!(
        matches!(result,Err(RuntimeError::InsufficientDeviceCapacity{group,required:12,available:11})if group==WeightGroupId::new(3))
    );
    assert_eq!(
        (
            summary.checkpoint_bytes,
            summary.h2d_bytes,
            summary.h2d_bytes_attempted
        ),
        (0, 0, 0)
    );
    assert!(summary.failed);
    let resolution = named(&events, "selected weight resolution");
    assert_eq!(resolution.len(), 3);
    assert_eq!(field(resolution[0], "result"), "Ready");
    assert_eq!(field(resolution[1], "result"), "CapacityRefused");
    assert_eq!(field(resolution[2], "result"), "NotAttempted");
    assert_eq!(
        field(named(&events, "routing prefix finished")[0], "result"),
        "failed"
    );
    input_preserved(&r, input);
}
#[test]
fn failed_copy_and_cleanup_report_uncertain_bytes_without_false_completion() {
    let _guard = ok(TEST_LOCK.lock());
    let (_d, mut r, input) = fixture(
        68,
        ReferenceFaultPlan::new()
            .fail_populate_on_call(6)
            .fail_release_on_call(2),
    );
    warm(&mut r, 2, true);
    warm(&mut r, 3, false);
    let ((result, summary), events) = capture(|| {
        let mut token = TokenExecution::new(context(1));
        let result = token.route_and_prepare(&mut r, 1, 2, input);
        (result, token.finish())
    });
    assert!(matches!(result, Err(RuntimeError::DeviceCleanup { .. })));
    assert_eq!(
        (
            summary.checkpoint_bytes,
            summary.h2d_bytes_attempted,
            summary.h2d_bytes,
            summary.h2d_bytes_uncertain,
            summary.quarantined_bytes
        ),
        (0, 4, 0, 4, 4)
    );
    assert_eq!(summary.cleanup, CleanupStatus::Quarantined);
    let resolution = named(&events, "selected weight resolution");
    assert_eq!(field(resolution[1], "result"), "Failed");
    assert_eq!(field(resolution[1], "cleanup"), "Quarantined");
    assert_eq!(field(resolution[1], "device_ready"), "false");
    assert_eq!(
        field(named(&events, "routing prefix finished")[0], "result"),
        "failed"
    );
    assert_eq!(r.device_store().quarantined_bytes(), 4);
    assert_eq!(r.device_store().resident_bytes(), 44);
    assert!(r.host_store().group(WeightGroupId::new(4)).is_none());
    input_preserved(&r, input);
}
#[test]
fn partial_checkpoint_reads_remain_exact_and_valid_residency_survives() {
    let _guard = ok(TEST_LOCK.lock());
    let (dir, mut r, input) = fixture(68, ReferenceFaultPlan::new());
    warm(&mut r, 2, true);
    warm(&mut r, 3, false);
    let path = dir.path().join("routing.safetensors");
    let len = ok(std::fs::metadata(&path)).len();
    let file = ok(std::fs::OpenOptions::new().write(true).open(path));
    ok(file.set_len(len - 6));
    let mut token = TokenExecution::new(context(1));
    assert!(matches!(
        token.route_and_prepare(&mut r, 1, 2, input),
        Err(RuntimeError::Checkpoint {
            source: atlas_checkpoint::CheckpointError::PayloadShortRead { read: 2, .. },
            ..
        })
    ));
    let summary = token.finish();
    assert_eq!(
        (
            summary.checkpoint_bytes,
            summary.checkpoint_bytes_attempted,
            summary.h2d_bytes
        ),
        (6, 8, 12)
    );
    assert_eq!(r.device_store().resident_bytes(), 56);
    assert!(r.host_store().group(WeightGroupId::new(4)).is_none());
    input_preserved(&r, input);
}
fn waits_of(r: &Runtime<ReferenceDeviceMemory>) -> Vec<ReferenceOperation> {
    ok(r.device_memory().probe().timeline())
        .iter()
        .map(|event| event.operation())
        .collect()
}
fn is_linear_launch(operation: &ReferenceOperation) -> bool {
    *operation == ReferenceOperation::ExecuteLinear
}
fn is_router_readback(operation: &ReferenceOperation) -> bool {
    matches!(operation, ReferenceOperation::RouterReadback(_))
}
fn wait_after(marker: fn(&ReferenceOperation) -> bool) -> u64 {
    let (_d, mut r, input) = fixture(68, ReferenceFaultPlan::new());
    ok(TokenExecution::new(context(1)).route_and_prepare(&mut r, 1, 2, input));
    let mut waits = 0;
    let mut marked = false;
    for operation in waits_of(&r) {
        marked |= marker(&operation);
        if operation == ReferenceOperation::Memory(DeviceMemoryOperation::Synchronize) {
            waits += 1;
            if marked {
                return waits;
            }
        }
    }
    panic!("no wait follows the marked event");
}
fn transfer_wait(nth: u64) -> u64 {
    let (_d, mut r, input) = fixture(68, ReferenceFaultPlan::new());
    warm(&mut r, 2, true);
    warm(&mut r, 3, false);
    ok(TokenExecution::new(context(1)).route_and_prepare(&mut r, 1, 2, input));
    let (mut waits, mut transfers) = (0, 0);
    let mut after_populate = false;
    for operation in waits_of(&r) {
        match operation {
            ReferenceOperation::Memory(DeviceMemoryOperation::Synchronize) => {
                waits += 1;
                if after_populate {
                    transfers += 1;
                    if transfers == nth {
                        return waits;
                    }
                }
                after_populate = false;
            }
            ReferenceOperation::Memory(DeviceMemoryOperation::PopulateFromHost) => {
                after_populate = true;
            }
            _ => {}
        }
    }
    panic!("fewer than {nth} transfer waits");
}
#[test]
fn execution_readback_synchronization_and_score_cleanup_failures_keep_input_valid() {
    let _guard = ok(TEST_LOCK.lock());
    for faults in [
        ReferenceFaultPlan::new().fail_execute_linear_on_call(1),
        ReferenceFaultPlan::new().fail_wait_on_call(wait_after(is_linear_launch)),
        ReferenceFaultPlan::new().fail_router_readback_on_call(1),
        ReferenceFaultPlan::new().fail_wait_on_call(wait_after(is_router_readback)),
        ReferenceFaultPlan::new().fail_release_on_call(1),
    ] {
        let (_d, mut r, input) = fixture(68, faults);
        let ((result, summary), events) = capture(|| {
            let mut token = TokenExecution::new(context(1));
            let result = token.route_and_prepare(&mut r, 1, 2, input);
            (result, token.finish())
        });
        assert!(result.is_err());
        assert_eq!(summary.selected_expert_count, 0);
        assert!(summary.failed);
        assert_eq!(named(&events, "routing operation summary").len(), 1);
        assert_eq!(named(&events, "expert selected").len(), 0);
        assert_eq!(named(&events, "selected weight resolution").len(), 0);
        assert_eq!(named(&events, "routing prefix finished").len(), 1);
        assert_eq!(
            field(named(&events, "routing prefix finished")[0], "result"),
            "failed"
        );
        input_preserved(&r, input);
    }
}

#[test]
fn score_staging_cleanup_is_reported_even_when_execution_failed_before_readback() {
    let _guard = ok(TEST_LOCK.lock());
    let (_d, mut r, input) = fixture(68, ReferenceFaultPlan::new().fail_execute_linear_on_call(1));
    let mut token = TokenExecution::new(context(1));
    assert!(token.route_and_prepare(&mut r, 1, 2, input).is_err());
    let summary = token.finish();
    assert_eq!(summary.cleanup, CleanupStatus::Released);
    input_preserved(&r, input);
}
#[test]
fn saturated_measurements_never_turn_success_into_a_failure() {
    let _guard = ok(TEST_LOCK.lock());
    let (_d, mut r, input) = fixture(68, ReferenceFaultPlan::new());
    let mut m = RoutingMeasurements {
        execution_nanoseconds: u128::MAX,
        synchronization_nanoseconds: u128::MAX,
        score_readback_nanoseconds: u128::MAX,
        score_readback_bytes: u64::MAX,
        score_readback_bytes_attempted: u64::MAX,
        ..RoutingMeasurements::default()
    };
    let outcome = ok(r.execute_router_scheduler_action(
        SchedulerAction::Execute {
            operation_index: 1,
            input: OperationInput::Activation {
                execution: context(1),
                activation: input,
            },
        },
        &mut m,
    ));
    assert!(matches!(outcome, RouterActionOutcome::Routed(_)));
    assert_eq!(m.score_readback_bytes, u64::MAX);
    assert!(m.measurement_saturated);
    input_preserved(&r, input);
}

#[test]
fn unselected_expert_is_not_loaded_or_staged() {
    let _guard = ok(TEST_LOCK.lock());
    let (_d, mut r, input) = fixture_top_k(68, ReferenceFaultPlan::new(), 2);
    let mut token = TokenExecution::new(context(1));
    let decision = ok(token.route_and_prepare(&mut r, 1, 2, input));
    assert_eq!(
        decision.selected_groups().collect::<Vec<_>>(),
        vec![WeightGroupId::new(4), WeightGroupId::new(2)]
    );
    let summary = token.finish();
    assert_eq!(
        (
            summary.selected_expert_count,
            summary.storage_hits,
            summary.checkpoint_bytes,
            summary.h2d_bytes
        ),
        (2, 2, 24, 24)
    );
    assert!(r.host_store().group(WeightGroupId::new(3)).is_none());
    assert!(r.device_store().group(WeightGroupId::new(3)).is_none());
    assert_eq!(
        r.residency_state(WeightGroupId::new(3))
            .expect("group")
            .device(),
        TierState::Absent
    );
    input_preserved(&r, input);
}
#[test]
fn repeated_tokens_emit_separate_summaries_and_reuse_bounded_weight_residency() {
    let _guard = ok(TEST_LOCK.lock());
    let (_d, mut r, input) = fixture(68, ReferenceFaultPlan::new());
    let (_, events) = capture(|| {
        for position in 1..=24 {
            let mut token = TokenExecution::new(context(position));
            ok(token.route_and_prepare(&mut r, 1, 2, input));
            let summary = token.finish();
            assert_eq!(summary.selected_expert_count, 3);
            if position == 1 {
                assert_eq!(
                    (
                        summary.storage_hits,
                        summary.checkpoint_bytes,
                        summary.h2d_bytes
                    ),
                    (3, 36, 36)
                );
            } else {
                assert_eq!(
                    (
                        summary.vram_hits,
                        summary.checkpoint_bytes,
                        summary.h2d_bytes
                    ),
                    (3, 0, 0)
                );
            }
            input_preserved(&r, input);
        }
    });
    let summaries = named(&events, "token routing summary");
    assert_eq!(summaries.len(), 24);
    for (summary, position) in summaries.iter().zip(1..=24) {
        assert_eq!(field(summary, "execution_trace_id"), "501");
        assert_eq!(field(summary, "token_id"), "0");
        assert_eq!(field(summary, "token_position"), position.to_string());
        assert_eq!(field(summary, "selected_expert_count"), "3");
    }
    assert_eq!(r.device_store().resident_bytes(), 68);
}
#[test]
fn caller_combines_routing_steps_for_one_token_without_retaining_histories() {
    let _guard = ok(TEST_LOCK.lock());
    let (_d, mut r, input) = fixture(68, ReferenceFaultPlan::new());
    let (summary, events) = capture(|| {
        let mut token = TokenExecution::new(context(3));
        ok(token.route_and_prepare(&mut r, 1, 2, input));
        ok(token.route_and_prepare(&mut r, 1, 2, input));
        token.finish()
    });
    assert_eq!(
        (
            summary.selected_expert_count,
            summary.storage_hits,
            summary.vram_hits
        ),
        (6, 3, 3)
    );
    assert_eq!((summary.checkpoint_bytes, summary.h2d_bytes), (36, 36));
    assert_eq!(named(&events, "routing operation summary").len(), 2);
    assert_eq!(named(&events, "routing prefix finished").len(), 2);
    assert_eq!(named(&events, "token routing summary").len(), 1);
    input_preserved(&r, input);
}
#[test]
fn transfer_synchronization_failure_keeps_confirmed_bytes_distinct_from_publication() {
    let _guard = ok(TEST_LOCK.lock());
    let (_d, mut r, input) = fixture(
        68,
        ReferenceFaultPlan::new().fail_wait_on_call(transfer_wait(4)),
    );
    warm(&mut r, 2, true);
    warm(&mut r, 3, false);
    let mut token = TokenExecution::new(context(1));
    assert!(matches!(
        token.route_and_prepare(&mut r, 1, 2, input),
        Err(RuntimeError::DeviceSynchronize { .. })
    ));
    let summary = token.finish();
    assert_eq!(
        (
            summary.checkpoint_bytes,
            summary.h2d_bytes,
            summary.h2d_bytes_attempted,
            summary.h2d_bytes_uncertain
        ),
        (0, 12, 12, 0)
    );
    assert!(r.device_store().group(WeightGroupId::new(4)).is_none());
    assert_eq!(r.device_store().resident_bytes(), 44);
    input_preserved(&r, input);
}
#[test]
fn every_router_or_selected_weight_allocation_failure_releases_all_partial_owners() {
    let _guard = ok(TEST_LOCK.lock());
    for call in 4..=13 {
        let (_d, mut r, input) = fixture(68, ReferenceFaultPlan::new().fail_allocate_on_call(call));
        let mut token = TokenExecution::new(context(1));
        assert!(
            token.route_and_prepare(&mut r, 1, 2, input).is_err(),
            "allocation {call}"
        );
        assert!(token.finish().failed);
        assert_eq!(r.host_store().reserved_bytes(), 0);
        assert_eq!(r.device_store().reserved_bytes(), 0);
        assert_eq!(r.device_store().quarantined_bytes(), 0);
        input_preserved(&r, input);
        let probe = r.device_memory().probe();
        drop(r);
        let mut seen = std::collections::BTreeSet::new();
        for e in ok(probe.timeline()) {
            if e.operation() == ReferenceOperation::Memory(DeviceMemoryOperation::Release) {
                assert_ne!(e.release_kind(), Some(ReleaseKind::DropFallback));
                assert!(seen.insert(e.allocation()));
            }
        }
    }
}

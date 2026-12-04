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
type Event = std::collections::BTreeMap<String, String>;
#[derive(Default)]
struct Fields(Event);
impl tracing::field::Visit for Fields {
    fn record_debug(&mut self, f: &tracing::field::Field, v: &dyn std::fmt::Debug) {
        self.0.insert(f.name().into(), format!("{v:?}"));
    }
    fn record_str(&mut self, f: &tracing::field::Field, v: &str) {
        self.0.insert(f.name().into(), v.into());
    }
}
struct Capture(std::sync::Arc<std::sync::Mutex<Vec<Event>>>);
impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for Capture {
    fn on_event(&self, e: &tracing::Event<'_>, _: tracing_subscriber::layer::Context<'_, S>) {
        let mut f = Fields::default();
        e.record(&mut f);
        ok(self.0.lock()).push(f.0);
    }
}
fn setup_waits() -> u64 {
    let (_d, r, ..) = fixture(80, ReferenceFaultPlan::new());
    ok(r.device_memory().probe().events())
        .iter()
        .filter(|event| event.operation() == DeviceMemoryOperation::Synchronize)
        .count() as u64
}
#[test]
fn every_attempt_has_exactly_one_terminal_result_and_cleanup_is_not_execution_status() {
    let _guard = ok(TEST_LOCK.lock());
    use tracing_subscriber::layer::SubscriberExt;
    for mode in 0..5 {
        let faults = match mode {
            2 => ReferenceFaultPlan::new().fail_execute_linear_on_call(1),
            3 => ReferenceFaultPlan::new().fail_wait_on_call(setup_waits() + 1),
            4 => ReferenceFaultPlan::new().fail_release_on_call(1),
            _ => ReferenceFaultPlan::new(),
        };
        let (_d, mut r, input, decision) = fixture(if mode == 1 { 8 } else { 80 }, faults);
        let sink = std::sync::Arc::new(std::sync::Mutex::new(vec![]));
        let subscriber = tracing_subscriber::registry().with(Capture(std::sync::Arc::clone(&sink)));
        let mut m = ExpertMeasurements::default();
        let result = tracing::subscriber::with_default(subscriber, || {
            r.execute_expert_scheduler_action(
                SchedulerAction::ExecuteRouted {
                    operation_index: 1,
                    input: OperationInput::Activation {
                        execution: context(8),
                        activation: if mode == 0 {
                            ActivationId::new(999)
                        } else {
                            input
                        },
                    },
                    decision,
                },
                &mut m,
            )
        });
        assert!(result.is_err());
        let events = ok(sink.lock());
        let terminal: Vec<_> = events
            .iter()
            .filter(|e| {
                e.get("message").map(String::as_str) == Some("selected expert operation finished")
            })
            .collect();
        assert_eq!(terminal.len(), 1, "mode {mode}");
        assert_eq!(
            terminal[0].get("result").map(String::as_str),
            Some("failed")
        );
        assert_eq!(
            terminal[0].get("token_position").map(String::as_str),
            Some("8")
        );
        assert_eq!(
            m.cleanup,
            match mode {
                0 | 1 => CleanupStatus::NotNeeded,
                4 => CleanupStatus::Quarantined,
                _ => CleanupStatus::Released,
            }
        );
        assert_eq!(read(&r, input), bytes(&[1., 2.]));
        assert_eq!(r.activation_store().resident_bytes(), 8);
    }
}
#[allow(
    dead_code,
    reason = "the shared-expert fixture is included whole; this target uses a subset"
)]
mod shared_fixtures {
    include!("../runtime/support/shared_expert.rs");
}
use shared_fixtures::*;
fn shared_events(faults: ReferenceFaultPlan) -> (Result<(), RuntimeError>, Vec<Event>) {
    use tracing_subscriber::layer::SubscriberExt;
    let (_d, mut r, input, decision) = shared_fixture(Spec::lifecycle(), faults);
    let sink = std::sync::Arc::new(std::sync::Mutex::new(vec![]));
    let subscriber = tracing_subscriber::registry().with(Capture(std::sync::Arc::clone(&sink)));
    let result = tracing::subscriber::with_default(subscriber, || run(&mut r, input, decision));
    let events = ok(sink.lock()).clone();
    (result.map(|_| ()), events)
}
fn with_message<'a>(events: &'a [Event], message: &str) -> Vec<&'a Event> {
    events
        .iter()
        .filter(|e| e.get("message").map(String::as_str) == Some(message))
        .collect()
}
#[test]
fn the_shared_expert_has_its_own_event_and_is_never_counted_as_a_routed_expert() {
    let _guard = ok(TEST_LOCK.lock());
    let (result, events) = shared_events(ReferenceFaultPlan::new());
    assert!(result.is_ok());
    let routed = with_message(&events, "expert execution finished");
    // Ascending candidate order (ordinals 0, 1, 3), each keeping its rank.
    let order: Vec<_> = routed
        .iter()
        .map(|e| {
            (
                e["candidate_ordinal"].as_str(),
                e["selection_rank"].as_str(),
            )
        })
        .collect();
    assert_eq!(order, [("0", "2"), ("1", "0"), ("3", "1")]);
    assert!(routed.iter().all(|e| e["result"] == "contribution_ready"));
    assert!(routed.iter().all(|e| !e.contains_key("shared_expert")));
    let shared = with_message(&events, "shared expert execution finished");
    assert_eq!(shared.len(), 1);
    assert_eq!(shared[0]["result"], "contribution_ready");
    assert_eq!(shared[0]["shared_expert"], "true");
    assert_eq!(shared[0]["group_id"], SHARED_GROUP.to_string());
    let terminal = with_message(&events, "selected expert operation finished");
    assert_eq!(terminal.len(), 1);
    assert_eq!(terminal[0]["result"], "completed");
    assert_eq!(terminal[0]["scope"], "selected_and_shared_experts");
}
#[test]
fn a_shared_expert_failure_is_reported_once_and_ends_the_operation_failed() {
    let _guard = ok(TEST_LOCK.lock());
    let (result, events) = shared_events(
        ReferenceFaultPlan::new()
            .fail_numerical_on_call(NumericalPrimitive::BlockScaledFp8Linear, 2),
    );
    assert!(result.is_err());
    let routed = with_message(&events, "expert execution finished");
    assert_eq!(routed.len(), 3);
    assert!(routed.iter().all(|e| e["result"] == "contribution_ready"));
    let shared = with_message(&events, "shared expert execution finished");
    assert_eq!(shared.len(), 1);
    assert_eq!(shared[0]["result"], "failed");
    let terminal = with_message(&events, "selected expert operation finished");
    assert_eq!(terminal.len(), 1);
    assert_eq!(terminal[0]["result"], "failed");
}

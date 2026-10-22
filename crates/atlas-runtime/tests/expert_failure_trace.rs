use atlas_backends::*;
use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_core::*;
use atlas_runtime::*;
#[path = "support/expert.rs"]
mod fixtures;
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
#[test]
fn every_attempt_has_exactly_one_terminal_result_and_cleanup_is_not_execution_status() {
    use tracing_subscriber::layer::SubscriberExt;
    for mode in 0..5 {
        let faults = match mode {
            2 => ReferenceFaultPlan::new().fail_execute_linear_on_call(1),
            3 => ReferenceFaultPlan::new().fail_synchronize_linear_on_call(1),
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

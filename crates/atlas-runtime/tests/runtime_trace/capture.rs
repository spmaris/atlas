//! Tracing event capture shared by the tests of this binary. Callers hold
//! `TEST_LOCK` around a capture themselves.

use atlas_testkit::ok;

pub(crate) type Event = std::collections::BTreeMap<String, String>;

pub(crate) struct CapturedEvent {
    pub(crate) message: String,
    pub(crate) fields: Event,
}

#[derive(Default)]
struct Fields(Event);

impl tracing::field::Visit for Fields {
    fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
        self.0.insert(field.name().into(), format!("{value:?}"));
    }

    fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
        self.0.insert(field.name().into(), value.into());
    }
}

struct Capture(std::sync::Arc<std::sync::Mutex<Vec<Event>>>);

impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for Capture {
    fn on_event(&self, event: &tracing::Event<'_>, _: tracing_subscriber::layer::Context<'_, S>) {
        let mut fields = Fields::default();
        event.record(&mut fields);
        ok(self.0.lock()).push(fields.0);
    }
}

pub(crate) fn capture<T>(body: impl FnOnce() -> T) -> (T, Vec<Event>) {
    use tracing_subscriber::layer::SubscriberExt;
    let sink = std::sync::Arc::new(std::sync::Mutex::new(vec![]));
    let subscriber = tracing_subscriber::registry().with(Capture(std::sync::Arc::clone(&sink)));
    let value = tracing::subscriber::with_default(subscriber, body);
    let events = std::mem::take(&mut *ok(sink.lock()));
    (value, events)
}

pub(crate) fn capture_diagnostics<T>(body: impl FnOnce() -> T) -> (T, Vec<CapturedEvent>) {
    let (value, events) = capture(body);
    let events = events
        .into_iter()
        .map(|mut fields| CapturedEvent {
            message: fields.remove("message").unwrap_or_default(),
            fields,
        })
        .collect();
    (value, events)
}

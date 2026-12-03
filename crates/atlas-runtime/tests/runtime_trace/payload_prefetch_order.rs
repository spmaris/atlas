use atlas_backend_cpu::*;
use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_core::*;
use atlas_runtime::*;
mod fixtures {
    include!("../runtime/support/routing.rs");
}
use crate::TEST_LOCK;
use fixtures::*;

type Event = std::collections::BTreeMap<String, String>;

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

fn resolutions<T>(body: impl FnOnce() -> T) -> (T, Vec<(String, String)>) {
    use tracing_subscriber::layer::SubscriberExt;
    let sink = std::sync::Arc::new(std::sync::Mutex::new(vec![]));
    let subscriber = tracing_subscriber::registry().with(Capture(std::sync::Arc::clone(&sink)));
    let value = tracing::subscriber::with_default(subscriber, body);
    let events = ok(sink.lock()).clone();
    let order = events
        .iter()
        .filter(|e| e.get("message").map(String::as_str) == Some("selected weight resolution"))
        .map(|e| {
            let get = |key: &str| e.get(key).cloned().unwrap_or_default();
            (get("group_id"), get("result"))
        })
        .collect();
    (value, order)
}

fn pair(group: &str, result: &str) -> (String, String) {
    (group.to_owned(), result.to_owned())
}

fn host_bytes(r: &Runtime<ReferenceDeviceMemory>, group: u64) -> Vec<Vec<u8>> {
    let group = ok(r
        .host_store()
        .group(WeightGroupId::new(group))
        .ok_or("missing"));
    group.tensors().map(|t| t.bytes().to_vec()).collect()
}

#[test]
fn host_resident_groups_resolve_before_storage_loads_and_match_the_serial_result() {
    let _guard = ok(TEST_LOCK.lock());
    // Ranks: group 4, group 2, group 3. Group 3 is host resident; 4 and 2 are
    // storage misses read ahead together.
    let (_d, mut r, input) = fixture(68, ReferenceFaultPlan::new());
    warm(&mut r, 3, false);
    let (decision, order) = resolutions(|| {
        let mut token = TokenExecution::new(context(1));
        let decision = ok(token.route_and_prepare(&mut r, 1, 2, input));
        let summary = token.finish();
        assert_eq!((summary.storage_hits, summary.ram_hits), (2, 1));
        assert!(summary.payload_wait_nanoseconds > 0);
        decision
    });
    assert_eq!(
        order,
        vec![pair("3", "Ready"), pair("4", "Ready"), pair("2", "Ready")]
    );

    let (_d2, mut serial, input2) = fixture(68, ReferenceFaultPlan::new());
    for group in decision.selected_groups() {
        warm(&mut serial, group.value(), false);
    }
    let mut token = TokenExecution::new(context(1));
    ok(token.route_and_prepare(&mut serial, 1, 2, input2));
    for group in decision.selected_groups() {
        assert_eq!(
            host_bytes(&r, group.value()),
            host_bytes(&serial, group.value())
        );
    }
    assert_eq!(
        r.host_store().resident_bytes(),
        serial.host_store().resident_bytes()
    );
    assert_eq!(
        r.device_store().resident_bytes(),
        serial.device_store().resident_bytes()
    );
    input_preserved(&r, input);
}

#[test]
fn a_failed_read_resolves_earlier_host_groups_and_errors_the_first_load_group() {
    let _guard = ok(TEST_LOCK.lock());
    let (dir, mut r, input) = fixture(68, ReferenceFaultPlan::new());
    warm(&mut r, 3, false);
    let path = dir.path().join("routing.safetensors");
    let len = ok(std::fs::metadata(&path)).len();
    let file = ok(std::fs::OpenOptions::new().write(true).open(path));
    ok(file.set_len(len - 6));
    let (result, order) = resolutions(|| {
        let mut token = TokenExecution::new(context(1));
        token.route_and_prepare(&mut r, 1, 2, input)
    });
    assert!(matches!(
        result,
        Err(RuntimeError::Checkpoint { group, .. }) if group == WeightGroupId::new(4)
    ));
    assert_eq!(
        order,
        vec![
            pair("3", "Ready"),
            pair("4", "Failed"),
            pair("2", "NotAttempted")
        ]
    );
    assert!(r.device_store().group(WeightGroupId::new(3)).is_some());
    for group in [2, 4] {
        assert!(r.host_store().group(WeightGroupId::new(group)).is_none());
    }
    assert_eq!(r.host_store().reserved_bytes(), 0);
    assert_eq!(r.device_store().reserved_bytes(), 0);
    input_preserved(&r, input);
}

#[test]
fn a_host_group_upload_error_drains_the_batch_and_the_next_operation_works() {
    let _guard = ok(TEST_LOCK.lock());
    let (_d, mut r, input) = fixture(68, ReferenceFaultPlan::new().fail_populate_on_call(6));
    warm(&mut r, 2, true);
    warm(&mut r, 3, false);
    let mut token = TokenExecution::new(context(1));
    assert!(token.route_and_prepare(&mut r, 1, 2, input).is_err());
    let failed = token.finish();
    assert!(failed.failed);
    assert_eq!(failed.checkpoint_bytes, 0);
    assert_eq!(r.host_store().reserved_bytes(), 0);
    assert_eq!(r.device_store().reserved_bytes(), 0);
    assert!(r.host_store().group(WeightGroupId::new(4)).is_none());
    assert!(r.payload_pool_bytes() > 0);
    assert_eq!(r.payload_buffers_recycled(), 0);

    ok(r.recover_device_group(WeightGroupId::new(3)));
    let mut token = TokenExecution::new(context(2));
    ok(token.route_and_prepare(&mut r, 1, 2, input));
    let summary = token.finish();
    assert_eq!((summary.storage_hits, summary.ram_hits), (1, 1));
    assert!(r.payload_buffers_recycled() > 0);
    assert_eq!(r.host_store().reserved_bytes(), 0);
    input_preserved(&r, input);
}

#[test]
fn consecutive_operations_reuse_the_same_reader_threads() {
    let _guard = ok(TEST_LOCK.lock());
    let (_d, mut r, input) = fixture(68, ReferenceFaultPlan::new());
    assert_eq!(r.payload_reader_threads(), 0);
    let mut started = 0;
    for position in 1..=6 {
        let mut token = TokenExecution::new(context(position));
        ok(token.route_and_prepare(&mut r, 1, 2, input));
        assert!(!token.finish().failed);
        for group in [2, 3, 4] {
            ok(r.evict_device_group(WeightGroupId::new(group)));
            ok(r.evict_host_group(WeightGroupId::new(group)));
        }
        if position == 1 {
            started = r.payload_reader_threads();
            assert!(started > 0 && started <= 8);
        }
    }
    assert_eq!(r.payload_reader_threads(), started);
}

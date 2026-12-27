//! How often a failed group is read: once by the request that meets it, and
//! once more by the next.

use atlas_backend_cpu::ReferenceFaultPlan;
use atlas_testkit::ok;

use crate::TEST_LOCK;
use crate::capture::{Event, capture};
use crate::generation_trace::{request, runtime};

fn groups(events: &[Event], message: &str) -> Vec<String> {
    events
        .iter()
        .filter(|e| e.get("message").map(String::as_str) == Some(message))
        .map(|e| e.get("group_id").cloned().unwrap_or_default())
        .collect()
}

#[test]
fn a_failed_group_is_read_once_per_request() {
    let _guard = ok(TEST_LOCK.lock());
    let (dir, mut runtime) = runtime(ReferenceFaultPlan::new());
    for entry in ok(std::fs::read_dir(dir.path())) {
        let path = ok(entry).path();
        if path.extension().is_some_and(|name| name == "safetensors") {
            ok(ok(std::fs::OpenOptions::new().write(true).open(path)).set_len(0));
        }
    }
    const STARTED: &str = "starting host weight-group load";
    const RETRIED: &str = "a failed host weight-group load gets one new attempt";

    let (first, events) = capture(|| runtime.generate(request(4)));
    assert!(first.is_err());
    let failed = groups(&events, STARTED);
    assert_eq!(failed.len(), 1, "{failed:?}");
    assert!(groups(&events, RETRIED).is_empty());

    for _ in 0..2 {
        let (next, events) = capture(|| runtime.generate(request(4)));
        assert!(next.is_err());
        assert_eq!(groups(&events, RETRIED), failed);
        assert_eq!(groups(&events, STARTED), failed);
    }
}

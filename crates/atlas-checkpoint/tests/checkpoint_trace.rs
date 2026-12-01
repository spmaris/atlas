// Capturing tests live in their own binary: tracing caches callsite interest per process, so a concurrent non-capturing test can make a capture miss events.
mod support;

use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use support::{require_ok, write_safetensors};

#[test]
fn checkpoint_read_observation_identifies_retained_shard_and_bytes() {
    let directory = require_ok(tempfile::tempdir());
    let path = directory.path().join("observed.safetensors");
    write_safetensors(&path, &[("weight", "U8", &[4_u64], &[4, 3, 2, 1])]);
    let index = require_ok(CheckpointIndex::open(CheckpointSource::SingleFile(path)));
    let expected_shard = index.shards()[0].id().value();

    let (payload, events) =
        support::capture_diagnostics(|| index.read_tensor_payload_exact("weight", 4));

    assert_eq!(require_ok(payload).bytes(), &[4, 3, 2, 1]);
    let completed = support::find_event(&events, "completed exact checkpoint tensor payload read");
    assert_eq!(support::field(completed, "tensor"), "weight");
    assert_eq!(
        support::field(completed, "retained_shard_id"),
        expected_shard.to_string()
    );
    assert_eq!(support::field(completed, "payload_read_bytes"), "4");
    assert_eq!(support::field(completed, "requested_bytes"), "4");
}

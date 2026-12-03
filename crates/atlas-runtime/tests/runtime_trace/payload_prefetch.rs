use atlas_backend_cpu::*;
use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_core::*;
use atlas_runtime::*;
mod fixtures {
    include!("../runtime/support/routing.rs");
}
use crate::TEST_LOCK;
use fixtures::*;

fn host_bytes(r: &Runtime<ReferenceDeviceMemory>, group: u64) -> Vec<Vec<u8>> {
    let group = ok(r
        .host_store()
        .group(WeightGroupId::new(group))
        .ok_or("missing"));
    group.tensors().map(|t| t.bytes().to_vec()).collect()
}

#[test]
fn several_storage_misses_match_the_serially_warmed_result() {
    let _guard = ok(TEST_LOCK.lock());
    let (_d, mut prefetched, input) = fixture(68, ReferenceFaultPlan::new());
    let mut token = TokenExecution::new(context(1));
    let decision = ok(token.route_and_prepare(&mut prefetched, 1, 2, input));
    let summary = token.finish();
    assert_eq!(
        (
            summary.selected_expert_count,
            summary.storage_hits,
            summary.checkpoint_bytes,
            summary.checkpoint_bytes_attempted,
            summary.h2d_bytes
        ),
        (3, 3, 36, 36, 36)
    );
    assert!(summary.preparation_nanoseconds > 0);

    let (_d2, mut serial, input2) = fixture(68, ReferenceFaultPlan::new());
    for group in decision.selected_groups() {
        warm(&mut serial, group.value(), false);
    }
    let mut token = TokenExecution::new(context(1));
    ok(token.route_and_prepare(&mut serial, 1, 2, input2));
    for group in decision.selected_groups() {
        assert_eq!(
            host_bytes(&prefetched, group.value()),
            host_bytes(&serial, group.value())
        );
    }
    assert_eq!(
        prefetched.host_store().resident_bytes(),
        serial.host_store().resident_bytes()
    );
    assert_eq!(
        prefetched.device_store().resident_bytes(),
        serial.device_store().resident_bytes()
    );
    input_preserved(&prefetched, input);
}

#[test]
fn a_failed_read_among_several_misses_fails_the_first_group_and_commits_nothing() {
    let _guard = ok(TEST_LOCK.lock());
    let (dir, mut r, input) = fixture(68, ReferenceFaultPlan::new());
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
        (6, 8, 0)
    );
    for group in [2, 3, 4] {
        assert!(r.host_store().group(WeightGroupId::new(group)).is_none());
    }
    assert_eq!(r.host_store().reserved_bytes(), 0);
    assert_eq!(r.host_store().resident_bytes(), 32);
    input_preserved(&r, input);
}

#[test]
fn per_stage_timers_split_a_storage_load_and_stay_zero_on_a_device_hit() {
    let _guard = ok(TEST_LOCK.lock());
    let (_d, mut r, input) = fixture(68, ReferenceFaultPlan::new());
    let mut token = TokenExecution::new(context(1));
    ok(token.route_and_prepare(&mut r, 1, 2, input));
    let loaded = token.finish();
    assert_eq!(loaded.storage_hits, 3);
    assert!(loaded.payload_read_nanoseconds > 0);
    assert!(loaded.payload_wait_nanoseconds > 0);
    assert!(loaded.payload_allocation_nanoseconds > 0);
    assert!(loaded.device_allocation_nanoseconds > 0);
    assert!(loaded.h2d_copy_nanoseconds > 0);
    assert_eq!(loaded.eviction_nanoseconds, 0);

    let mut token = TokenExecution::new(context(2));
    ok(token.route_and_prepare(&mut r, 1, 2, input));
    let hit = token.finish();
    assert_eq!((hit.vram_hits, hit.storage_hits), (3, 0));
    assert_eq!(
        [
            hit.payload_allocation_nanoseconds,
            hit.payload_read_nanoseconds,
            hit.payload_wait_nanoseconds,
            hit.device_allocation_nanoseconds,
            hit.h2d_copy_nanoseconds,
            hit.eviction_nanoseconds,
        ],
        [0; 6]
    );
}

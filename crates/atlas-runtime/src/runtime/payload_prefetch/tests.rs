use std::sync::{Arc, mpsc::channel};

use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use tempfile::TempDir;

use super::*;
use crate::runtime::embedding_rows::EmbeddingRowCache;
use crate::runtime::payload_buffer_pool::PayloadBufferPool;
use crate::runtime::payload_readers::PayloadReaders;

const LENGTH: usize = 100;

fn require_ok<T, E: std::fmt::Debug>(result: Result<T, E>) -> T {
    match result {
        Ok(value) => value,
        Err(error) => panic!("unexpected error: {error:?}"),
    }
}

fn fixture() -> (TempDir, Arc<CheckpointIndex>) {
    let directory = require_ok(tempfile::tempdir());
    let header = format!(
        "{{\"t\":{{\"dtype\":\"U8\",\"shape\":[{LENGTH}],\"data_offsets\":[0,{LENGTH}]}}}}"
    );
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(header.as_bytes());
    file.extend_from_slice(&[7_u8; LENGTH]);
    let path = directory.path().join("m.safetensors");
    require_ok(std::fs::write(&path, file));
    let index = require_ok(CheckpointIndex::open(CheckpointSource::SingleFile(path)));
    (directory, Arc::new(index))
}

fn read_of(index: &CheckpointIndex) -> PayloadRead {
    index.read_tensor_payload_exact_timed("t", LENGTH as u64)
}

fn group(value: u64) -> WeightGroupId {
    WeightGroupId::new(value)
}

fn present(slots: &VecDeque<Option<PayloadRead>>) -> Vec<bool> {
    slots.iter().map(Option::is_some).collect()
}

#[test]
fn a_group_is_taken_while_a_later_group_has_not_replied() {
    let (_directory, index) = fixture();
    let (reply, results) = channel();
    let mut prefetch = PayloadPrefetch {
        in_flight: Some(InFlight::new(
            results,
            vec![(group(1), 2), (group(2), 1)],
            3,
        )),
        ..PayloadPrefetch::default()
    };
    require_ok(reply.send((1, Some(read_of(&index)))));
    require_ok(reply.send((0, Some(read_of(&index)))));
    let first = prefetch.take_group(group(1));
    assert_eq!(present(&first), vec![true, true]);
    assert!(prefetch.in_flight.is_some());

    require_ok(reply.send((2, Some(read_of(&index)))));
    drop(reply);
    let second = prefetch.take_group(group(2));
    assert_eq!(present(&second), vec![true]);
    assert!(prefetch.in_flight.is_none());
    assert!(prefetch.take_group(group(2)).is_empty());
}

#[test]
fn replies_of_later_groups_are_kept_when_they_arrive_first() {
    let (_directory, index) = fixture();
    let (reply, results) = channel();
    let mut prefetch = PayloadPrefetch {
        in_flight: Some(InFlight::new(
            results,
            vec![(group(1), 1), (group(2), 1)],
            2,
        )),
        ..PayloadPrefetch::default()
    };
    require_ok(reply.send((1, Some(read_of(&index)))));
    require_ok(reply.send((0, Some(read_of(&index)))));
    assert_eq!(present(&prefetch.take_group(group(1))), vec![true]);
    assert_eq!(present(&prefetch.take_group(group(2))), vec![true]);
    drop(reply);
}

#[test]
fn a_disconnected_channel_leaves_the_missing_slots_empty() {
    let (_directory, index) = fixture();
    let (reply, results) = channel();
    let mut prefetch = PayloadPrefetch {
        in_flight: Some(InFlight::new(
            results,
            vec![(group(1), 2), (group(2), 1)],
            3,
        )),
        ..PayloadPrefetch::default()
    };
    require_ok(reply.send((0, Some(read_of(&index)))));
    drop(reply);
    assert_eq!(present(&prefetch.take_group(group(1))), vec![true, false]);
    assert_eq!(present(&prefetch.take_group(group(2))), vec![false]);
}

#[test]
fn clearing_after_a_partial_take_returns_the_other_buffers_to_the_pool() {
    let (_directory, index) = fixture();
    let capacity = match read_of(&index) {
        Ok((payload, _)) => payload.into_buffer().capacity(),
        Err(error) => panic!("unexpected error: {error:?}"),
    };
    let (reply, results) = channel();
    let mut source = PayloadSource {
        checkpoint: Arc::clone(&index),
        prefetch: PayloadPrefetch {
            in_flight: Some(InFlight::new(
                results,
                vec![(group(1), 1), (group(2), 1), (group(3), 1)],
                3,
            )),
            ..PayloadPrefetch::default()
        },
        readers: PayloadReaders::new(Arc::clone(&index)),
        pool: PayloadBufferPool::with_cap(10 * capacity),
        reads: crate::runtime::qwen4::ReadStore::default(),
        embedding_rows: EmbeddingRowCache::default(),
    };
    for position in 0..3 {
        require_ok(reply.send((position, Some(read_of(&index)))));
    }
    drop(reply);
    assert_eq!(present(&source.prefetch.take_group(group(1))), vec![true]);
    source.clear_prefetch();
    assert_eq!(source.pool.bytes(), 2 * capacity);
    assert!(source.prefetch.in_flight.is_none());
    assert!(source.prefetch.take_group(group(2)).is_empty());
}

#[test]
fn ending_retention_returns_every_held_batch_to_the_pool() {
    let (_directory, index) = fixture();
    let capacity = match read_of(&index) {
        Ok((payload, _)) => payload.into_buffer().capacity(),
        Err(error) => panic!("unexpected error: {error:?}"),
    };
    let (early_reply, early) = channel();
    let (late_reply, late) = channel();
    let mut source = PayloadSource {
        checkpoint: Arc::clone(&index),
        prefetch: PayloadPrefetch {
            earlier: vec![InFlight::new(early, vec![(group(1), 1), (group(2), 1)], 2)],
            in_flight: Some(InFlight::new(late, vec![(group(3), 1)], 1)),
            ..PayloadPrefetch::default()
        },
        readers: PayloadReaders::new(Arc::clone(&index)),
        pool: PayloadBufferPool::with_cap(10 * capacity),
        reads: crate::runtime::qwen4::ReadStore::default(),
        embedding_rows: EmbeddingRowCache::default(),
    };
    source.retain_prefetch(true);
    for position in 0..2 {
        require_ok(early_reply.send((position, Some(read_of(&index)))));
    }
    require_ok(late_reply.send((0, Some(read_of(&index)))));
    drop((early_reply, late_reply));
    assert_eq!(source.prefetch.pending().count(), 3);
    source.finish_prefetch();
    assert_eq!(source.prefetch.pending().count(), 3);
    assert_eq!(present(&source.prefetch.take_group(group(2))), vec![true]);
    source.retain_prefetch(false);
    assert_eq!(source.prefetch.pending().count(), 0);
    assert!(source.prefetch.earlier.is_empty());
    assert!(source.prefetch.in_flight.is_none());
    assert_eq!(source.pool.bytes(), 2 * capacity);
}

/// Payload reads of one expert: three from GGUF, six from safetensors.
#[test]
fn an_expert_of_a_gguf_is_three_reads() {
    use atlas_testkit::{
        deepseek_adapter_fixture::adapter_tiny, deepseek_gguf_fixture::DenseStorage,
    };

    let tiny = adapter_tiny(1);
    let index = tiny.index();
    let plan = tiny.plan(&index);
    let gguf = tiny.as_gguf(DenseStorage::Bf16, 1);
    for ((index, plan), reads) in [((index, plan), 6), (gguf.load(), 3)] {
        let mut groups = require_ok(build_expected_groups(&plan));
        mark_shared_ranges(&mut groups, &index);
        let mut experts = 0;
        for group in groups.values() {
            let companions = group.tensors.iter().filter(|t| t.shares_range_with_next);
            if matches!(group.kind, WeightGroupKind::Expert { .. }) {
                experts += 1;
                assert_eq!(group.tensors.len() - companions.count(), reads);
            } else {
                assert_eq!(companions.count(), 0);
            }
        }
        assert_eq!(experts, 24);
    }
}

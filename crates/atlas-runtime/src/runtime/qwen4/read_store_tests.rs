use super::read_store::{ReadStore, STORED_BATCHES};
use super::reads::Reads;
use crate::runtime::payload_readers::ReadJob;

fn job(name: &str, offset: u64) -> ReadJob {
    ReadJob {
        name: name.to_owned(),
        tensor_byte_len: 1024,
        byte_offset: offset,
        byte_len: 8,
        shape: vec![1, 4],
        buffer: None,
        companion: None,
    }
}

fn marker(reads: Option<Reads>) -> Option<Vec<Vec<u8>>> {
    match reads {
        Some(Reads::Ready(rows)) => Some(rows),
        _ => None,
    }
}

#[test]
fn a_batch_with_the_same_ranges_is_taken_once() {
    let mut store = ReadStore::default();
    let jobs = [job("a", 0), job("b", 8)];
    store.put_for_test(&jobs, Reads::Ready(vec![vec![1], vec![2]]));
    assert_eq!(
        marker(store.take_for_test(&jobs)),
        Some(vec![vec![1], vec![2]])
    );
    assert_eq!(marker(store.take_for_test(&jobs)), None);
}

#[test]
fn a_batch_with_other_ranges_is_not_taken() {
    let mut store = ReadStore::default();
    store.put_for_test(&[job("a", 0), job("b", 8)], Reads::Ready(vec![vec![1]]));
    assert!(store.take_for_test(&[job("a", 0)]).is_none());
    assert!(store.take_for_test(&[job("b", 8), job("a", 0)]).is_none());
    assert!(store.take_for_test(&[job("a", 0), job("b", 16)]).is_none());
    assert!(store.take_for_test(&[job("c", 0), job("b", 8)]).is_none());
    assert_eq!(store.len(), 1);
}

#[test]
fn the_oldest_batches_are_dropped_past_the_bound() {
    let mut store = ReadStore::default();
    for at in 0..=STORED_BATCHES as u64 {
        store.put_for_test(&[job("a", at)], Reads::Ready(vec![vec![at as u8]]));
    }
    assert_eq!(store.len(), STORED_BATCHES);
    assert!(store.take_for_test(&[job("a", 0)]).is_none());
    assert_eq!(
        marker(store.take_for_test(&[job("a", STORED_BATCHES as u64)])),
        Some(vec![vec![STORED_BATCHES as u8]])
    );
}

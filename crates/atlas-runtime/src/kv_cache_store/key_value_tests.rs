use atlas_backend::BackendKind;
use atlas_testkit::ok;

use super::*;

struct TestAllocation {
    bytes: u64,
}

impl DeviceAllocation for TestAllocation {
    fn device_id(&self) -> DeviceId {
        cpu()
    }

    fn byte_len(&self) -> u64 {
        self.bytes
    }

    fn is_released(&self) -> bool {
        false
    }
}

fn cpu() -> DeviceId {
    DeviceId::new(BackendKind::Cpu, 0)
}

/// 4 rows of 1 head x 2 dimensions of F32: 8 bytes per row, 32 in total.
fn geometry(role: KvCacheRole) -> KvCacheGeometry {
    KvCacheGeometry::new(0, role, 4, 1, 2, StoredDType::F32)
}

fn cache(role: KvCacheRole) -> (KvCacheStore<TestAllocation>, KvCacheId) {
    let mut store = KvCacheStore::new(KvCacheStoreCapacity::new(1 << 10), cpu());
    let id = ok(store.reserve(geometry(role)));
    let bytes = ok(geometry(role).total_bytes());
    let mut staged = StagedKvCache::new(
        id,
        geometry(role),
        cpu(),
        DeviceKvCacheSpan::new(0, 0, bytes),
    );
    staged.push_allocation(TestAllocation { bytes }, bytes);
    match store.commit(id, staged) {
        Ok(()) => (store, id),
        Err(failure) => panic!("commit failed: {:?}", failure.error()),
    }
}

fn extending(role: KvCacheRole, rows: u64) -> (KvCacheStore<TestAllocation>, KvCacheId) {
    let (mut store, id) = cache(role);
    for _ in 0..rows {
        ok(store.begin_extension(id, 1));
        ok(store.commit_extension(id));
    }
    ok(store.begin_extension(id, 1));
    (store, id)
}

fn is_store_error(
    result: Result<impl Sized, KvCacheViewError>,
    expected: &KvCacheStoreError,
) -> bool {
    matches!(result, Err(KvCacheViewError::Store(error)) if &error == expected)
}

#[test]
fn the_window_view_spans_the_tail_rows_and_the_pending_row() {
    let (store, id) = extending(KvCacheRole::KeyValue, 3);
    // Pending row 3: a window of three rows is rows 1..=3, 24 bytes from row 1.
    let view = ok(store.pending_key_value_rows_view(id, 1));
    assert_eq!((view.offset(), view.length()), (8, 24));
    let whole = ok(store.pending_key_value_rows_view(id, 0));
    assert_eq!((whole.offset(), whole.length()), (0, 32));
    let own = ok(store.pending_key_value_rows_view(id, 3));
    assert_eq!((own.offset(), own.length()), (24, 8));
}

#[test]
fn a_window_starting_after_the_pending_row_is_refused() {
    let (store, id) = extending(KvCacheRole::KeyValue, 2);
    assert!(is_store_error(
        store.pending_key_value_rows_view(id, 3),
        &KvCacheStoreError::RowRangeInvalid {
            id,
            first_row: 3,
            pending_row: 2
        }
    ));
    assert!(is_store_error(
        store.pending_key_value_rows_view(id, u64::MAX),
        &KvCacheStoreError::RowRangeInvalid {
            id,
            first_row: u64::MAX,
            pending_row: 2
        }
    ));
}

#[test]
fn the_window_views_refuse_a_cache_that_is_not_key_value() {
    for role in [
        KvCacheRole::Key,
        KvCacheRole::Value,
        KvCacheRole::KeyAndValuePlanes,
    ] {
        let (mut store, id) = extending(role, 1);
        let expected = KvCacheStoreError::KeyValueRoleRequired { id };
        assert!(is_store_error(
            store.pending_key_value_rows_view(id, 0),
            &expected
        ));
        assert!(is_store_error(
            store.pending_key_value_row_mut(id),
            &expected
        ));
    }
}

#[test]
fn the_window_views_need_exactly_one_outstanding_pending_row() {
    let (mut store, id) = cache(KvCacheRole::KeyValue);
    let missing = KvCacheStoreError::MissingExtension { id };
    assert!(is_store_error(
        store.pending_key_value_rows_view(id, 0),
        &missing
    ));
    assert!(is_store_error(
        store.pending_key_value_row_mut(id),
        &missing
    ));
    ok(store.begin_extension(id, 2));
    let two = KvCacheStoreError::PendingRowCount { id, rows: 2 };
    assert!(is_store_error(
        store.pending_key_value_rows_view(id, 0),
        &two
    ));
    assert!(is_store_error(store.pending_key_value_row_mut(id), &two));
}

#[test]
fn an_unknown_cache_is_a_typed_error() {
    let (mut store, id) = cache(KvCacheRole::KeyValue);
    ok(store.evict(id));
    assert!(is_store_error(
        store.pending_key_value_rows_view(id, 0),
        &KvCacheStoreError::UnknownCache { id }
    ));
    // The extension check comes first for the writable row: an evicted cache
    // has none outstanding.
    assert!(is_store_error(
        store.pending_key_value_row_mut(id),
        &KvCacheStoreError::MissingExtension { id }
    ));
}

#[test]
fn the_writable_pending_row_is_the_row_past_the_committed_ones() {
    let (mut store, id) = extending(KvCacheRole::KeyValue, 2);
    let (_, offset) = ok(store.pending_key_value_row_mut(id));
    assert_eq!(offset, 16);
}

#[test]
fn a_fifth_row_cannot_open_so_no_pending_row_exists_past_the_allocation() {
    let (mut store, id) = extending(KvCacheRole::KeyValue, 3);
    ok(store.cancel_extension(id));
    ok(store.begin_extension(id, 1));
    ok(store.commit_extension(id));
    assert!(matches!(
        store.begin_extension(id, 1),
        Err(KvCacheStoreError::SequenceCapacityExceeded { .. })
    ));
    let missing = KvCacheStoreError::MissingExtension { id };
    assert!(is_store_error(
        store.pending_key_value_rows_view(id, 0),
        &missing
    ));
    assert!(is_store_error(
        store.pending_key_value_row_mut(id),
        &missing
    ));
}

#[test]
fn a_committed_plane_range_views_earlier_rows_of_one_plane() {
    let (store, id) = extending(KvCacheRole::KeyAndValuePlanes, 3);
    // Capacity 4 rows of 8 bytes: key plane at 0, value plane at 32.
    let key = ok(store.committed_plane_range_view(id, KvPlane::Key, 1, 2));
    assert_eq!((key.offset(), key.length()), (8, 16));
    let value = ok(store.committed_plane_range_view(id, KvPlane::Value, 0, 3));
    assert_eq!((value.offset(), value.length()), (32, 24));
}

#[test]
fn a_committed_plane_range_past_the_committed_rows_is_refused() {
    let (store, id) = extending(KvCacheRole::KeyAndValuePlanes, 2);
    // The pending row is not committed, so rows 0..3 pass the two committed ones.
    for (first_row, rows) in [(0, 3), (2, 1), (1, 2), (u64::MAX, 2), (1, u64::MAX)] {
        assert!(is_store_error(
            store.committed_plane_range_view(id, KvPlane::Key, first_row, rows),
            &KvCacheStoreError::CommittedRowRangeExceeded {
                id,
                first_row,
                rows,
                committed_rows: 2
            }
        ));
    }
    assert!(
        store
            .committed_plane_range_view(id, KvPlane::Key, 0, 2)
            .is_ok()
    );
}

#[test]
fn a_committed_plane_range_needs_a_known_two_plane_cache() {
    let (store, id) = extending(KvCacheRole::KeyValue, 1);
    assert!(is_store_error(
        store.committed_plane_range_view(id, KvPlane::Key, 0, 1),
        &KvCacheStoreError::TwoPlaneRoleRequired { id }
    ));
    let (mut store, id) = cache(KvCacheRole::KeyAndValuePlanes);
    ok(store.evict(id));
    assert!(is_store_error(
        store.committed_plane_range_view(id, KvPlane::Key, 0, 0),
        &KvCacheStoreError::UnknownCache { id }
    ));
}

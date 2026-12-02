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

/// 4 rows x 2 heads x 2 dimensions of F32: 16 bytes per row, 64 in total.
fn geometry() -> KvCacheGeometry {
    KvCacheGeometry::new(3, KvCacheRole::KeyValue, 4, 2, 2, StoredDType::F32)
}

fn staged(id: KvCacheId) -> StagedKvCache<TestAllocation> {
    let mut staged = StagedKvCache::new(id, geometry(), cpu(), DeviceKvCacheSpan::new(0, 0, 64));
    staged.push_allocation(TestAllocation { bytes: 64 }, 64);
    staged
}

fn store(capacity: u64) -> KvCacheStore<TestAllocation> {
    KvCacheStore::new(KvCacheStoreCapacity::new(capacity), cpu())
}

fn commit_cache(store: &mut KvCacheStore<TestAllocation>) -> KvCacheId {
    let id = ok(store.reserve(geometry()));
    match store.commit(id, staged(id)) {
        Ok(()) => id,
        Err(failure) => panic!("commit failed: {:?}", failure.error()),
    }
}

fn corrupt_span(store: &mut KvCacheStore<TestAllocation>, id: KvCacheId, span: DeviceKvCacheSpan) {
    match store.caches.get_mut(&id) {
        Some(cache) => cache.span = span,
        None => panic!("cache is not resident"),
    }
}

#[test]
fn evicted_cache_keeps_its_unreleased_allocation() {
    let mut store = store(64);
    let id = commit_cache(&mut store);
    let evicted = ok(store.evict(id));
    assert_eq!(evicted.allocations().len(), 1);
    assert_eq!(evicted.allocations()[0].byte_len(), 64);
    assert!(!evicted.allocations()[0].allocation().is_released());
}

#[test]
fn quarantined_bytes_permanently_shrink_admissible_capacity() {
    let mut store = store(128);
    let id = commit_cache(&mut store);
    ok(store.evict(id));
    ok(store.quarantine_bytes(64));
    assert_eq!(store.quarantined_bytes(), 64);
    assert_eq!(store.available_bytes(), 64);
    let second = commit_cache(&mut store);
    assert_eq!(second, KvCacheId::new(2));
    assert!(matches!(
        store.reserve(geometry()),
        Err(KvCacheStoreError::CapacityExceeded {
            resident: 64,
            quarantined: 64,
            capacity: 128,
            ..
        })
    ));
    assert!(matches!(
        store.quarantine_bytes(u64::MAX),
        Err(KvCacheStoreError::QuarantineOverflow)
    ));
    assert_eq!(store.quarantined_bytes(), 64);
}

#[test]
fn quarantine_counts_resident_and_reserved_bytes_in_its_overflow_check() {
    let mut store = store(128);
    commit_cache(&mut store);
    let reserved = ok(store.reserve(geometry()));
    // Quarantined alone this fits; with 64 resident and 64 reserved it overflows.
    assert!(matches!(
        store.quarantine_bytes(u64::MAX - 100),
        Err(KvCacheStoreError::QuarantineOverflow)
    ));
    assert_eq!(store.quarantined_bytes(), 0);
    assert_eq!(store.resident_bytes(), 64);
    assert_eq!(store.reserved_bytes(), 64);
    ok(store.cancel_reservation(reserved));
}

#[test]
fn quarantine_may_exceed_capacity_but_then_admits_nothing() {
    let mut store = store(128);
    ok(store.quarantine_bytes(200));
    assert_eq!(store.quarantined_bytes(), 200);
    assert_eq!(store.available_bytes(), 0);
    assert!(matches!(
        store.reserve(geometry()),
        Err(KvCacheStoreError::CapacityExceeded {
            quarantined: 200,
            capacity: 128,
            ..
        })
    ));
}

#[test]
fn commit_repeats_the_admission_inequality_and_hands_the_staged_cache_back() {
    let mut store = store(128);
    let id = ok(store.reserve(geometry()));
    ok(store.quarantine_bytes(80));
    let failure = match store.commit(id, staged(id)) {
        Ok(()) => panic!("commit was admitted past the capacity"),
        Err(value) => value,
    };
    assert!(matches!(
        failure.error(),
        KvCacheStoreError::CapacityExceeded {
            requested: 64,
            resident: 0,
            reserved: 0,
            quarantined: 80,
            capacity: 128,
        }
    ));
    let (_, staged_back) = failure.into_parts();
    assert_eq!(staged_back.allocations().len(), 1);
    assert!(store.cache(id).is_none());
    assert_eq!(store.resident_bytes(), 0);
    assert_eq!(store.reserved_bytes(), 64);
    ok(store.cancel_reservation(id));
    assert_eq!(store.reserved_bytes(), 0);
}

#[test]
fn reserve_counts_its_own_reserved_bytes_in_the_admission_sum() {
    let mut store = store(64);
    let id = ok(store.reserve(geometry()));
    assert_eq!(store.available_bytes(), 0);
    assert!(matches!(
        store.check_admission(1, store.reserved_bytes()),
        Err(KvCacheStoreError::CapacityExceeded { reserved: 64, .. })
    ));
    ok(store.cancel_reservation(id));
}

fn is_out_of_bounds(error: &KvCacheStoreError, offset: u64, length: u64) -> bool {
    matches!(
        error,
        KvCacheStoreError::SpanOutOfBounds { offset: o, length: l, allocation_bytes: 64 }
            if *o == offset && *l == length
    )
}

#[test]
fn begin_extension_refuses_a_span_outside_the_allocation() {
    let mut store = store(64);
    let id = commit_cache(&mut store);
    corrupt_span(&mut store, id, DeviceKvCacheSpan::new(0, 16, 64));
    match store.begin_extension(id, 4) {
        Err(error) => assert!(is_out_of_bounds(&error, 16, 64), "{error:?}"),
        Ok(extension) => panic!("span past the allocation was admitted: {extension:?}"),
    }
    assert!(store.extensions.is_empty());
    // Three rows end exactly at the allocation's last byte.
    ok(store.begin_extension(id, 3));
}

#[test]
fn commit_extension_span_failure_leaves_the_extension_outstanding() {
    let mut store = store(64);
    let id = commit_cache(&mut store);
    ok(store.begin_extension(id, 2));
    corrupt_span(&mut store, id, DeviceKvCacheSpan::new(0, 48, 64));
    match store.commit_extension(id) {
        Err(error) => assert!(is_out_of_bounds(&error, 48, 32), "{error:?}"),
        Ok(rows) => panic!("span past the allocation was committed: {rows}"),
    }
    assert!(!store.extensions.is_empty());
    assert_eq!(store.cache(id).map(DeviceKvCache::committed_rows), Some(0));
    assert!(matches!(
        store.extension_view_mut(id),
        Err(KvCacheViewError::Store(error)) if is_out_of_bounds(&error, 48, 32)
    ));
    corrupt_span(&mut store, id, DeviceKvCacheSpan::new(0, 0, 64));
    assert_eq!(ok(store.commit_extension(id)), 2);
}

#[test]
fn committed_rows_view_refuses_a_span_outside_the_allocation() {
    let mut store = store(64);
    let id = commit_cache(&mut store);
    ok(store.begin_extension(id, 4));
    ok(store.commit_extension(id));
    corrupt_span(&mut store, id, DeviceKvCacheSpan::new(0, 16, 64));
    assert!(matches!(
        store.committed_rows_view(id),
        Err(KvCacheViewError::Store(error)) if is_out_of_bounds(&error, 16, 64)
    ));
}

#[test]
fn misaligned_and_overflowing_spans_are_typed_errors() {
    let mut store = store(64);
    let id = commit_cache(&mut store);
    corrupt_span(&mut store, id, DeviceKvCacheSpan::new(0, 2, 64));
    assert!(matches!(
        store.begin_extension(id, 1),
        Err(KvCacheStoreError::MisalignedOffset { offset: 2 })
    ));
    corrupt_span(&mut store, id, DeviceKvCacheSpan::new(0, u64::MAX - 3, 64));
    assert!(matches!(
        store.begin_extension(id, 1),
        Err(KvCacheStoreError::SpanOverflow)
    ));
    assert!(store.extensions.is_empty());
}

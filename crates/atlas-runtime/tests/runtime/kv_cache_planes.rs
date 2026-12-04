use atlas_backend::{DeviceAllocation, DeviceId};
use atlas_core::{KvCacheId, StoredDType};
use atlas_runtime::{
    DeviceKvCacheSpan, KvCacheGeometry, KvCacheRole, KvCacheStore, KvCacheStoreCapacity,
    KvCacheStoreError, KvCacheViewError, StagedKvCache,
};
use atlas_testkit::ok;

struct TestAllocation {
    bytes: u64,
}

impl DeviceAllocation for TestAllocation {
    fn device_id(&self) -> DeviceId {
        DeviceId::new(atlas_backend_cpu::CPU_BACKEND, 0)
    }

    fn byte_len(&self) -> u64 {
        self.bytes
    }

    fn is_released(&self) -> bool {
        false
    }
}

/// 3 rows x 2 heads x 2 dimensions: 16 bytes per plane row, 96 for both planes.
fn planes(rows: u64) -> KvCacheGeometry {
    KvCacheGeometry::new(
        0,
        KvCacheRole::KeyAndValuePlanes,
        rows,
        2,
        2,
        StoredDType::F32,
    )
}

fn commit(
    store: &mut KvCacheStore<TestAllocation>,
    geometry: KvCacheGeometry,
    bytes: u64,
) -> KvCacheId {
    let id = ok(store.reserve(geometry));
    let mut staged = StagedKvCache::new(
        id,
        geometry,
        DeviceId::new(atlas_backend_cpu::CPU_BACKEND, 0),
        DeviceKvCacheSpan::new(0, 0, bytes),
    );
    staged.push_allocation(TestAllocation { bytes }, bytes);
    match store.commit(id, staged) {
        Ok(()) => id,
        Err(failure) => panic!("commit failed: {:?}", failure.error()),
    }
}

#[test]
fn two_plane_total_is_twice_the_plane_and_overflow_is_refused() {
    assert_eq!(ok(planes(3).row_bytes()), 16);
    assert_eq!(ok(planes(3).total_bytes()), 96);
    let shared = KvCacheGeometry::new(0, KvCacheRole::KeyValue, 3, 2, 2, StoredDType::F32);
    assert_eq!(ok(shared.total_bytes()), 48);
    let half = u64::MAX / 4;
    let huge = KvCacheGeometry::new(
        0,
        KvCacheRole::KeyAndValuePlanes,
        half,
        1,
        1,
        StoredDType::F32,
    );
    assert_eq!(huge.total_bytes(), Err(KvCacheStoreError::GeometryOverflow));
}

#[test]
fn plane_views_cover_only_committed_rows_and_generic_views_refuse_two_plane() {
    let mut store = KvCacheStore::new(
        KvCacheStoreCapacity::new(96),
        DeviceId::new(atlas_backend_cpu::CPU_BACKEND, 0),
    );
    let id = commit(&mut store, planes(3), 96);
    assert_eq!(ok(store.committed_key_rows_view(id)).rows(), 0);
    ok(store.begin_extension(id, 1));
    assert_eq!(ok(store.committed_value_rows_view(id)).rows(), 0);
    assert!(matches!(
        store.extension_view_mut(id),
        Err(KvCacheViewError::Store(
            KvCacheStoreError::TwoPlaneRoleUnsupported { .. }
        ))
    ));
    ok(store.commit_extension(id));
    let keys = ok(store.committed_key_rows_view(id));
    assert_eq!(
        (keys.rows(), keys.view().offset(), keys.view().length()),
        (1, 0, 16)
    );
    let values = ok(store.committed_value_rows_view(id));
    assert_eq!(
        (
            values.rows(),
            values.view().offset(),
            values.view().length()
        ),
        (1, 48, 16)
    );
    assert!(matches!(
        store.committed_rows_view(id),
        Err(KvCacheViewError::Store(
            KvCacheStoreError::TwoPlaneRoleUnsupported { .. }
        ))
    ));
}

#[test]
fn plane_views_refuse_single_plane_roles_and_unknown_ids() {
    let mut store = KvCacheStore::new(
        KvCacheStoreCapacity::new(96),
        DeviceId::new(atlas_backend_cpu::CPU_BACKEND, 0),
    );
    let shared = KvCacheGeometry::new(0, KvCacheRole::KeyValue, 3, 2, 2, StoredDType::F32);
    let id = commit(&mut store, shared, 48);
    assert!(matches!(
        store.committed_key_rows_view(id),
        Err(KvCacheViewError::Store(
            KvCacheStoreError::TwoPlaneRoleRequired { .. }
        ))
    ));
    assert!(matches!(
        store.committed_value_rows_view(KvCacheId::new(99)),
        Err(KvCacheViewError::Store(
            KvCacheStoreError::UnknownCache { .. }
        ))
    ));
}

#[test]
fn available_bytes_is_zero_only_when_the_partition_is_used_up() {
    let mut store = KvCacheStore::new(
        KvCacheStoreCapacity::new(96),
        DeviceId::new(atlas_backend_cpu::CPU_BACKEND, 0),
    );
    assert_eq!(store.available_bytes(), 96);
    commit(&mut store, planes(2), 64);
    assert_eq!(store.available_bytes(), 32);
    commit(&mut store, planes(1), 32);
    assert_eq!(store.available_bytes(), 0);
}

use atlas_backend::DeviceMemoryOperation;
use atlas_backend_cpu::{ReferenceDeviceMemory, ReferenceFaultPlan, ReleaseKind};
use atlas_models::{
    ModelAdapter,
    synthetic::{SyntheticMoeAdapter, SyntheticMoeConfig},
};
use atlas_testkit::forward_fixture::build_synthetic_checkpoint;
use atlas_testkit::ok;

use super::*;
use crate::{
    ActivationStoreCapacity, DeviceStoreCapacity, HostStoreCapacity, KvCacheRole,
    KvCacheStoreCapacity, KvCacheStoreError, RuntimeDeviceCapacity,
};

type Reference = Runtime<ReferenceDeviceMemory>;

fn geometry() -> KvCacheGeometry {
    KvCacheGeometry::new(0, KvCacheRole::KeyValue, 4, 2, 2, StoredDType::F32)
}

fn runtime(faults: ReferenceFaultPlan) -> (tempfile::TempDir, Reference) {
    let config = SyntheticMoeConfig::tiny();
    let (directory, checkpoint, _) = build_synthetic_checkpoint(&config);
    let plan = ok(SyntheticMoeAdapter.build_plan(&config, &checkpoint));
    let capacity = ok(ok(RuntimeDeviceCapacity::new(
        DeviceStoreCapacity::new(65536),
        ActivationStoreCapacity::new(256),
    ))
    .with_kv_caches(KvCacheStoreCapacity::new(128)));
    let runtime = ok(Runtime::new(
        plan,
        checkpoint,
        HostStoreCapacity::new(65536),
        capacity,
        ReferenceDeviceMemory::with_reported_capacity_and_fault_plan(131_072, faults),
    ));
    (directory, runtime)
}

fn refused_commit(
    runtime: &mut Reference,
    quarantined: u64,
) -> (
    KvCacheId,
    StagedKvCache<<ReferenceDeviceMemory as DeviceMemoryBackend>::Allocation>,
    KvCacheFailure,
) {
    let cache = ok(runtime.kv_cache_store.reserve(geometry()));
    let allocation = ok(runtime.device_memory.allocate_device_bytes(64));
    let device = runtime.device_memory.device().id();
    let mut staged =
        StagedKvCache::new(cache, geometry(), device, DeviceKvCacheSpan::new(0, 0, 64));
    staged.push_allocation(allocation, 64);
    ok(runtime.kv_cache_store.quarantine_bytes(quarantined));
    let (source, staged) = match runtime.kv_cache_store.commit(cache, staged) {
        Ok(()) => panic!("commit was admitted past the quarantined capacity"),
        Err(failure) => failure.into_parts(),
    };
    assert!(matches!(source, KvCacheStoreError::CapacityExceeded { .. }));
    let primary = KvCacheFailure::Store {
        cache: Some(cache),
        source,
    };
    (cache, staged, primary)
}

fn release_count(runtime: &Reference, kind: Option<ReleaseKind>) -> usize {
    ok(runtime.device_memory.probe().events())
        .iter()
        .filter(|event| {
            event.operation() == DeviceMemoryOperation::Release && event.release_kind() == kind
        })
        .count()
}

#[test]
fn refused_commit_releases_once_and_cancels_the_reservation() {
    let (_directory, mut runtime) = runtime(ReferenceFaultPlan::new());
    let (cache, staged, primary) = refused_commit(&mut runtime, 80);
    assert_eq!(runtime.kv_cache_store.reserved_bytes(), 64);
    let error = runtime.cleanup_staged_kv_cache(cache, staged, primary);
    assert!(
        matches!(&error, RuntimeError::KvCache(failure)
        if matches!(failure.as_ref(), KvCacheFailure::Store {
            source: KvCacheStoreError::CapacityExceeded { .. }, ..
        })),
        "{error:?}"
    );
    assert_eq!(runtime.kv_cache_store.reserved_bytes(), 0);
    assert_eq!(runtime.kv_cache_store.resident_bytes(), 0);
    assert_eq!(runtime.kv_cache_store.quarantined_bytes(), 80);
    assert_eq!(release_count(&runtime, Some(ReleaseKind::Explicit)), 1);
    let probe = runtime.device_memory.probe();
    drop(runtime);
    let after = ok(probe.events());
    let explicit = after
        .iter()
        .filter(|event| event.release_kind() == Some(ReleaseKind::Explicit))
        .count();
    let fallback = after
        .iter()
        .filter(|event| event.release_kind() == Some(ReleaseKind::DropFallback))
        .count();
    assert_eq!(fallback, 0);
    assert_eq!(explicit, 1);
}

#[test]
fn failed_release_quarantines_then_cancels_the_reservation() {
    let (_directory, mut runtime) = runtime(ReferenceFaultPlan::new().fail_release_on_call(1));
    let (cache, staged, primary) = refused_commit(&mut runtime, 80);
    let error = runtime.cleanup_staged_kv_cache(cache, staged, primary);
    assert!(
        matches!(&error, RuntimeError::KvCache(failure)
        if matches!(failure.as_ref(), KvCacheFailure::Cleanup {
            release: Some(_), store: None, primary, ..
        } if matches!(primary.as_ref(), KvCacheFailure::Store {
            source: KvCacheStoreError::CapacityExceeded { .. }, ..
        }))),
        "{error:?}"
    );
    assert_eq!(runtime.kv_cache_store.reserved_bytes(), 0);
    assert_eq!(runtime.kv_cache_store.quarantined_bytes(), 80 + 64);
    assert_eq!(release_count(&runtime, None), 1);
    assert_eq!(release_count(&runtime, Some(ReleaseKind::Explicit)), 0);
    assert_eq!(release_count(&runtime, Some(ReleaseKind::DropFallback)), 1);
}

#[test]
fn failed_quarantine_keeps_the_reservation_and_reports_it() {
    let (_directory, mut runtime) = runtime(ReferenceFaultPlan::new().fail_release_on_call(1));
    let (cache, staged, primary) = refused_commit(&mut runtime, u64::MAX - 64);
    let error = runtime.cleanup_staged_kv_cache(cache, staged, primary);
    assert!(
        matches!(&error, RuntimeError::KvCache(failure)
        if matches!(failure.as_ref(), KvCacheFailure::Cleanup {
            release: Some(_),
            store: Some(store),
            primary,
            ..
        } if matches!(store.as_ref(), KvCacheStoreError::QuarantineOverflow)
            && matches!(primary.as_ref(), KvCacheFailure::Store {
                source: KvCacheStoreError::CapacityExceeded { .. }, ..
            }))),
        "{error:?}"
    );
    assert_eq!(runtime.kv_cache_store.reserved_bytes(), 64);
    assert_eq!(runtime.kv_cache_store.quarantined_bytes(), u64::MAX - 64);
}

#[test]
fn a_cancellation_error_is_carried_beside_the_primary() {
    let (_directory, mut runtime) = runtime(ReferenceFaultPlan::new());
    let (cache, staged, primary) = refused_commit(&mut runtime, 80);
    let other = KvCacheId::new(cache.value() + 40);
    let error = runtime.cleanup_staged_kv_cache(other, staged, primary);
    assert!(
        matches!(&error, RuntimeError::KvCache(failure)
        if matches!(failure.as_ref(), KvCacheFailure::Cleanup {
            release: None,
            store: Some(store),
            primary,
            ..
        } if matches!(store.as_ref(), KvCacheStoreError::ReservationMismatch { .. })
            && matches!(primary.as_ref(), KvCacheFailure::Store {
                source: KvCacheStoreError::CapacityExceeded { .. }, ..
            }))),
        "{error:?}"
    );
    assert_eq!(runtime.kv_cache_store.reserved_bytes(), 64);
}

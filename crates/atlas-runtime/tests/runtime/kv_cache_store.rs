use atlas_backend::{DeviceAllocation, DeviceId, DeviceMemoryOperation};
use atlas_backend_cpu::{
    AllocationSerial, DeviceMemoryEvent, ReferenceDeviceMemory, ReferenceFaultPlan,
    ReferenceMemoryProbe, ReleaseKind,
};
use atlas_core::{
    ExecutionContext, ExecutionTraceId, KvCacheId, StoredDType, TokenId, TokenPosition,
};
use atlas_models::{
    ModelAdapter,
    synthetic::{SyntheticMoeAdapter, SyntheticMoeConfig},
};
use atlas_runtime::{
    ActivationStoreCapacity, DeviceKvCacheSpan, DeviceStoreCapacity, HostStoreCapacity,
    KvCacheFailure, KvCacheGeometry, KvCacheGeometryFactor, KvCacheRole, KvCacheStore,
    KvCacheStoreCapacity, KvCacheStoreError, KvCacheViewError, OperationInput, Runtime,
    RuntimeDeviceCapacity, RuntimeDeviceCapacityError, RuntimeError, SchedulerAction,
    StagedKvCache,
};

use atlas_testkit::forward_fixture::*;
use atlas_testkit::ok as require_ok;

struct TestAllocation {
    device: DeviceId,
    bytes: u64,
    released: bool,
}

impl DeviceAllocation for TestAllocation {
    fn device_id(&self) -> DeviceId {
        self.device
    }

    fn byte_len(&self) -> u64 {
        self.bytes
    }

    fn is_released(&self) -> bool {
        self.released
    }
}

fn cpu() -> DeviceId {
    DeviceId::new(atlas_backend_cpu::CPU_BACKEND, 0)
}

fn allocation(device: DeviceId, bytes: u64) -> TestAllocation {
    TestAllocation {
        device,
        bytes,
        released: false,
    }
}

/// 4 rows x 2 heads x 2 dimensions of F32: 16 bytes per row, 64 in total.
fn geometry() -> KvCacheGeometry {
    KvCacheGeometry::new(3, KvCacheRole::KeyValue, 4, 2, 2, StoredDType::F32)
}

fn staged(id: KvCacheId, geometry: KvCacheGeometry, bytes: u64) -> StagedKvCache<TestAllocation> {
    let mut staged = StagedKvCache::new(id, geometry, cpu(), DeviceKvCacheSpan::new(0, 0, bytes));
    staged.push_allocation(allocation(cpu(), bytes), bytes);
    staged
}

fn store(capacity: u64) -> KvCacheStore<TestAllocation> {
    KvCacheStore::new(KvCacheStoreCapacity::new(capacity), cpu())
}

fn commit_cache(store: &mut KvCacheStore<TestAllocation>) -> KvCacheId {
    let id = require_ok(store.reserve(geometry()));
    match store.commit(id, staged(id, geometry(), 64)) {
        Ok(()) => id,
        Err(failure) => panic!("commit failed: {:?}", failure.error()),
    }
}

#[test]
fn geometry_bytes_are_checked_products() {
    assert_eq!(require_ok(geometry().row_bytes()), 16);
    assert_eq!(require_ok(geometry().total_bytes()), 64);
    assert_eq!(geometry().layer(), 3);
    assert_eq!(geometry().role(), KvCacheRole::KeyValue);
}

#[test]
fn identities_are_monotonic_and_a_stale_id_is_refused_everywhere() {
    let mut store = store(128);
    let first = commit_cache(&mut store);
    assert_eq!(first, KvCacheId::new(1));
    let evicted = require_ok(store.evict(first));
    assert_eq!(evicted.id(), first);

    let cancelled = require_ok(store.reserve(geometry()));
    assert_eq!(cancelled, KvCacheId::new(2));
    require_ok(store.cancel_reservation(cancelled));
    let second = commit_cache(&mut store);
    assert_eq!(second, KvCacheId::new(3));

    assert!(store.cache(first).is_none());
    assert!(matches!(
        store.evict(first),
        Err(KvCacheStoreError::UnknownCache { id }) if id == first
    ));
    assert!(matches!(
        store.begin_extension(first, 1),
        Err(KvCacheStoreError::UnknownCache { id }) if id == first
    ));
    assert!(matches!(
        store.committed_rows_view(first),
        Err(KvCacheViewError::Store(KvCacheStoreError::UnknownCache { id })) if id == first
    ));
    assert!(matches!(
        store.cancel_reservation(first),
        Err(KvCacheStoreError::MissingReservation { id }) if id == first
    ));
    assert_eq!(store.resident_ids(), vec![second]);
}

#[test]
fn zero_geometry_factors_are_typed_errors_before_any_state_change() {
    let mut store = store(1024);
    for (candidate, factor) in [
        (
            KvCacheGeometry::new(0, KvCacheRole::Key, 0, 2, 2, StoredDType::F32),
            KvCacheGeometryFactor::SequenceCapacity,
        ),
        (
            KvCacheGeometry::new(0, KvCacheRole::Key, 4, 0, 2, StoredDType::F32),
            KvCacheGeometryFactor::Heads,
        ),
        (
            KvCacheGeometry::new(0, KvCacheRole::Key, 4, 2, 0, StoredDType::F32),
            KvCacheGeometryFactor::HeadDimension,
        ),
    ] {
        match store.reserve(candidate) {
            Err(KvCacheStoreError::ZeroGeometry { factor: actual }) => assert_eq!(actual, factor),
            other => panic!("unexpected zero-geometry result: {other:?}"),
        }
        assert_eq!(store.reserved_bytes(), 0);
    }
    assert_eq!(require_ok(store.reserve(geometry())), KvCacheId::new(1));
}

#[test]
fn overflowing_geometry_is_a_typed_error_before_any_state_change() {
    let mut store = store(1024);
    for candidate in [
        KvCacheGeometry::new(0, KvCacheRole::Key, 1, u64::MAX, 2, StoredDType::F32),
        KvCacheGeometry::new(0, KvCacheRole::Key, 1, 1, u64::MAX, StoredDType::F32),
        KvCacheGeometry::new(0, KvCacheRole::Key, u64::MAX, 1, 1, StoredDType::F32),
    ] {
        assert!(matches!(
            store.reserve(candidate),
            Err(KvCacheStoreError::GeometryOverflow)
        ));
        assert_eq!(store.reserved_bytes(), 0);
    }
    assert_eq!(require_ok(store.reserve(geometry())), KvCacheId::new(1));
}

#[test]
fn only_f32_logical_dtype_is_accepted() {
    let mut store = store(1024);
    for dtype in [StoredDType::F16, StoredDType::U8, StoredDType::Bf16] {
        let candidate = KvCacheGeometry::new(0, KvCacheRole::Value, 4, 2, 2, dtype);
        assert!(matches!(
            store.reserve(candidate),
            Err(KvCacheStoreError::UnsupportedDType { actual }) if actual == dtype
        ));
    }
    assert_eq!(store.reserved_bytes(), 0);
}

#[test]
fn capacity_refusal_reports_counters_and_changes_nothing() {
    let mut store = store(100);
    commit_cache(&mut store);
    assert!(matches!(
        store.reserve(geometry()),
        Err(KvCacheStoreError::CapacityExceeded {
            requested: 64,
            resident: 64,
            reserved: 0,
            quarantined: 0,
            capacity: 100,
        })
    ));
    assert_eq!(store.reserved_bytes(), 0);
    assert_eq!(store.resident_bytes(), 64);
    let id = store.resident_ids()[0];
    require_ok(store.evict(id));
    assert_eq!(require_ok(store.reserve(geometry())), KvCacheId::new(2));
}

#[test]
fn zero_capacity_partition_refuses_every_reservation() {
    let mut store = store(0);
    assert!(matches!(
        store.reserve(geometry()),
        Err(KvCacheStoreError::CapacityExceeded {
            requested: 64,
            capacity: 0,
            ..
        })
    ));
    assert_eq!(store.available_bytes(), 0);
}

#[test]
fn second_creation_reservation_is_refused_naming_the_active_one() {
    let mut store = store(256);
    let first = require_ok(store.reserve(geometry()));
    assert!(matches!(
        store.reserve(geometry()),
        Err(KvCacheStoreError::ReservationInProgress { active }) if active == first
    ));
    assert_eq!(store.reserved_bytes(), 64);
    assert!(matches!(
        store.cancel_reservation(KvCacheId::new(9)),
        Err(KvCacheStoreError::ReservationMismatch { requested, active })
            if requested == KvCacheId::new(9) && active == first
    ));
    assert_eq!(store.reserved_bytes(), 64);
    require_ok(store.cancel_reservation(first));
    assert_eq!(store.reserved_bytes(), 0);
    assert!(matches!(
        store.cancel_reservation(first),
        Err(KvCacheStoreError::MissingReservation { .. })
    ));
}

#[test]
fn commit_publishes_atomically_with_zero_committed_rows() {
    let mut store = store(64);
    let id = require_ok(store.reserve(geometry()));
    assert!(store.cache(id).is_none());
    assert_eq!(store.reserved_bytes(), 64);
    require_ok(store.commit(id, staged(id, geometry(), 64)));
    let cache = match store.cache(id) {
        Some(value) => value,
        None => panic!("committed cache was not published"),
    };
    assert_eq!(cache.geometry(), geometry());
    assert_eq!(cache.device_id(), cpu());
    assert_eq!(cache.committed_rows(), 0);
    assert_eq!(cache.span(), DeviceKvCacheSpan::new(0, 0, 64));
    assert_eq!(cache.allocation_count(), 1);
    assert_eq!(cache.allocation_bytes(), 64);
    assert_eq!(store.resident_bytes(), 64);
    assert_eq!(store.reserved_bytes(), 0);
    assert_eq!(store.available_bytes(), 0);
}

#[test]
fn failed_commit_publishes_nothing_and_hands_the_staged_allocation_back() {
    let other = DeviceId::new(atlas_backend_cpu::CPU_BACKEND, 1);
    let mut candidates: Vec<(StagedKvCache<TestAllocation>, &str)> = Vec::new();
    candidates.push((
        staged(KvCacheId::new(7), geometry(), 64),
        "StagedIdentityMismatch",
    ));
    candidates.push((
        staged(
            KvCacheId::new(1),
            KvCacheGeometry::new(3, KvCacheRole::KeyValue, 4, 2, 2, StoredDType::F16),
            64,
        ),
        "LogicalDTypeMismatch",
    ));
    candidates.push((
        staged(
            KvCacheId::new(1),
            KvCacheGeometry::new(3, KvCacheRole::KeyValue, 8, 2, 2, StoredDType::F32),
            64,
        ),
        "GeometryMismatch",
    ));
    candidates.push((
        {
            let mut value = StagedKvCache::new(
                KvCacheId::new(1),
                geometry(),
                other,
                DeviceKvCacheSpan::new(0, 0, 64),
            );
            value.push_allocation(allocation(cpu(), 64), 64);
            value
        },
        "DeviceMismatch",
    ));
    candidates.push((
        {
            let mut value = StagedKvCache::new(
                KvCacheId::new(1),
                geometry(),
                cpu(),
                DeviceKvCacheSpan::new(0, 0, 64),
            );
            value.push_allocation(allocation(other, 64), 64);
            value
        },
        "AllocationDeviceMismatch",
    ));
    candidates.push((
        {
            let mut value = StagedKvCache::new(
                KvCacheId::new(1),
                geometry(),
                cpu(),
                DeviceKvCacheSpan::new(0, 0, 64),
            );
            value.push_allocation(
                TestAllocation {
                    device: cpu(),
                    bytes: 64,
                    released: true,
                },
                64,
            );
            value
        },
        "AllocationReleased",
    ));
    candidates.push((
        {
            let mut value = StagedKvCache::new(
                KvCacheId::new(1),
                geometry(),
                cpu(),
                DeviceKvCacheSpan::new(0, 0, 64),
            );
            value.push_allocation(allocation(cpu(), 32), 64);
            value
        },
        "AllocationByteMismatch",
    ));
    candidates.push((
        staged(KvCacheId::new(1), geometry(), 32),
        "ReservationByteMismatch",
    ));
    candidates.push((
        {
            let mut value = StagedKvCache::new(
                KvCacheId::new(1),
                geometry(),
                cpu(),
                DeviceKvCacheSpan::new(1, 0, 64),
            );
            value.push_allocation(allocation(cpu(), 64), 64);
            value
        },
        "MissingAllocation",
    ));
    candidates.push((
        {
            let mut value = StagedKvCache::new(
                KvCacheId::new(1),
                geometry(),
                cpu(),
                DeviceKvCacheSpan::new(0, 0, 32),
            );
            value.push_allocation(allocation(cpu(), 64), 64);
            value
        },
        "SpanLengthMismatch",
    ));
    candidates.push((
        {
            let mut value = StagedKvCache::new(
                KvCacheId::new(1),
                geometry(),
                cpu(),
                DeviceKvCacheSpan::new(0, 16, 64),
            );
            value.push_allocation(allocation(cpu(), 64), 64);
            value
        },
        "SpanOutOfBounds",
    ));
    candidates.push((
        {
            let mut value = StagedKvCache::new(
                KvCacheId::new(1),
                geometry(),
                cpu(),
                DeviceKvCacheSpan::new(0, u64::MAX, 64),
            );
            value.push_allocation(allocation(cpu(), 64), 64);
            value
        },
        "SpanOverflow",
    ));

    let mut store = store(64);
    let id = require_ok(store.reserve(geometry()));
    for (candidate, expected) in candidates {
        let failure = match store.commit(id, candidate) {
            Ok(()) => panic!("{expected}: mismatching cache was committed"),
            Err(value) => value,
        };
        let name = format!("{:?}", failure.error());
        assert!(
            name.starts_with(expected),
            "expected {expected}, received {name}"
        );
        assert!(!failure.staged().allocations().is_empty());
        let (_, staged_back) = failure.into_parts();
        assert!(!staged_back.allocations().is_empty());
        assert!(store.cache(id).is_none());
        assert_eq!(store.resident_bytes(), 0);
        assert_eq!(store.reserved_bytes(), 64);
    }
    require_ok(store.commit(id, staged(id, geometry(), 64)));
    assert_eq!(store.resident_bytes(), 64);
}

#[test]
fn commit_without_a_matching_reservation_is_refused_and_returns_the_staged_cache() {
    let mut store = store(64);
    let failure = match store.commit(KvCacheId::new(1), staged(KvCacheId::new(1), geometry(), 64)) {
        Ok(()) => panic!("commit without reservation succeeded"),
        Err(value) => value,
    };
    assert!(matches!(
        failure.error(),
        KvCacheStoreError::MissingReservation { .. }
    ));
    let first = require_ok(store.reserve(geometry()));
    let failure = match store.commit(KvCacheId::new(5), staged(KvCacheId::new(5), geometry(), 64)) {
        Ok(()) => panic!("commit for the wrong reservation succeeded"),
        Err(value) => value,
    };
    assert!(matches!(
        failure.error(),
        KvCacheStoreError::ReservationMismatch { .. }
    ));
    assert_eq!(store.reserved_bytes(), 64);
    require_ok(store.cancel_reservation(first));
}

#[test]
fn append_is_atomic_and_rows_past_the_committed_length_are_unreadable() {
    let mut store = store(64);
    let id = commit_cache(&mut store);
    assert_eq!(require_ok(store.committed_rows_view(id)).rows(), 0);
    assert_eq!(require_ok(store.committed_rows_view(id)).view().length(), 0);

    let extension = require_ok(store.begin_extension(id, 2));
    assert_eq!(extension.id(), id);
    assert_eq!(extension.first_row(), 0);
    assert_eq!(extension.rows(), 2);
    {
        let writable = require_ok(store.extension_view_mut(id));
        assert_eq!(writable.first_row(), 0);
        assert_eq!(writable.rows(), 2);
        assert_eq!(writable.view().offset(), 0);
        assert_eq!(writable.view().length(), 32);
    }
    assert_eq!(require_ok(store.committed_rows_view(id)).view().length(), 0);
    assert_eq!(require_ok(store.commit_extension(id)), 2);
    let view = require_ok(store.committed_rows_view(id));
    assert_eq!(view.rows(), 2);
    assert_eq!(view.view().offset(), 0);
    assert_eq!(view.view().length(), 32);

    let extension = require_ok(store.begin_extension(id, 1));
    assert_eq!(extension.first_row(), 2);
    {
        let writable = require_ok(store.extension_view_mut(id));
        assert_eq!(writable.view().offset(), 32);
        assert_eq!(writable.view().length(), 16);
    }
    require_ok(store.cancel_extension(id));
    assert_eq!(require_ok(store.committed_rows_view(id)).rows(), 2);
    assert_eq!(
        match store.cache(id) {
            Some(value) => value.committed_rows(),
            None => panic!("cache disappeared"),
        },
        2
    );

    require_ok(store.begin_extension(id, 2));
    assert_eq!(require_ok(store.commit_extension(id)), 4);
    assert_eq!(require_ok(store.committed_rows_view(id)).rows(), 4);
}

#[test]
fn extension_refusals_change_nothing() {
    let mut store = store(64);
    let id = commit_cache(&mut store);
    assert!(matches!(
        store.begin_extension(id, 0),
        Err(KvCacheStoreError::ZeroExtensionRows)
    ));
    assert!(matches!(
        store.begin_extension(id, 5),
        Err(KvCacheStoreError::SequenceCapacityExceeded {
            committed: 0,
            requested: 5,
            capacity: 4,
            ..
        })
    ));
    assert!(matches!(
        store.begin_extension(KvCacheId::new(99), 1),
        Err(KvCacheStoreError::UnknownCache { .. })
    ));
    assert!(matches!(
        store.commit_extension(id),
        Err(KvCacheStoreError::MissingExtension { .. })
    ));
    assert!(matches!(
        store.cancel_extension(id),
        Err(KvCacheStoreError::MissingExtension { .. })
    ));

    require_ok(store.begin_extension(id, 4));
    require_ok(store.commit_extension(id));
    assert!(matches!(
        store.begin_extension(id, 1),
        Err(KvCacheStoreError::SequenceCapacityExceeded {
            committed: 4,
            requested: 1,
            capacity: 4,
            ..
        })
    ));
    assert!(matches!(
        store.begin_extension(id, u64::MAX),
        Err(KvCacheStoreError::SequenceCapacityExceeded { .. })
    ));
}

#[test]
fn a_second_extension_on_the_same_cache_is_refused_while_one_is_outstanding() {
    let mut store = store(128);
    let first = commit_cache(&mut store);
    let second = commit_cache(&mut store);
    require_ok(store.begin_extension(first, 1));
    assert!(matches!(
        store.begin_extension(first, 1),
        Err(KvCacheStoreError::ExtensionInProgress { active }) if active == first
    ));
    assert!(matches!(
        store.commit_extension(second),
        Err(KvCacheStoreError::MissingExtension { id }) if id == second
    ));
    assert!(matches!(
        store.cancel_extension(second),
        Err(KvCacheStoreError::MissingExtension { id }) if id == second
    ));
    assert!(matches!(
        store.extension_view_mut(second),
        Err(KvCacheViewError::Store(
            KvCacheStoreError::MissingExtension { .. }
        ))
    ));
    assert_eq!(require_ok(store.commit_extension(first)), 1);
}

#[test]
fn two_caches_may_be_extended_at_once_and_settle_independently() {
    let mut store = store(128);
    let first = commit_cache(&mut store);
    let second = commit_cache(&mut store);
    require_ok(store.begin_extension(first, 2));
    require_ok(store.begin_extension(second, 3));
    assert_eq!(store.cache(first).map(|c| c.committed_rows()), Some(0));
    assert_eq!(store.cache(second).map(|c| c.committed_rows()), Some(0));
    require_ok(store.cancel_extension(first));
    assert_eq!(require_ok(store.commit_extension(second)), 3);
    assert!(matches!(
        store.commit_extension(first),
        Err(KvCacheStoreError::MissingExtension { .. })
    ));
    assert_eq!(store.cache(first).map(|c| c.committed_rows()), Some(0));
    require_ok(store.begin_extension(first, 4));
    assert_eq!(require_ok(store.commit_extension(first)), 4);
}

#[test]
fn capacity_is_checked_per_cache_with_several_extensions_pending() {
    let mut store = store(128);
    let first = commit_cache(&mut store);
    let second = commit_cache(&mut store);
    require_ok(store.begin_extension(first, 4));
    // The first cache's pending rows do not use the second cache's capacity.
    require_ok(store.begin_extension(second, 4));
    require_ok(store.cancel_extension(second));
    assert!(matches!(
        store.begin_extension(second, 5),
        Err(KvCacheStoreError::SequenceCapacityExceeded {
            committed: 0,
            requested: 5,
            capacity: 4,
            ..
        })
    ));
    assert_eq!(require_ok(store.commit_extension(first)), 4);
    assert!(matches!(
        store.begin_extension(first, 1),
        Err(KvCacheStoreError::SequenceCapacityExceeded { .. })
    ));
}

#[test]
fn creation_and_extension_may_be_outstanding_together() {
    let mut store = store(128);
    let first = commit_cache(&mut store);
    require_ok(store.begin_extension(first, 2));
    let second = require_ok(store.reserve(geometry()));
    require_ok(store.commit(second, staged(second, geometry(), 64)));
    assert_eq!(require_ok(store.commit_extension(first)), 2);
    assert_eq!(store.resident_ids(), vec![first, second]);
}

#[test]
fn eviction_with_an_outstanding_extension_is_refused() {
    let mut store = store(64);
    let id = commit_cache(&mut store);
    require_ok(store.begin_extension(id, 1));
    assert!(matches!(
        store.evict(id),
        Err(KvCacheStoreError::EvictionWithExtension { id: active }) if active == id
    ));
    assert!(store.cache(id).is_some());
    assert_eq!(store.resident_bytes(), 64);
    require_ok(store.cancel_extension(id));
    require_ok(store.evict(id));
}

#[test]
fn eviction_returns_allocations_and_capacity() {
    let mut store = store(64);
    let id = commit_cache(&mut store);
    assert_eq!(store.available_bytes(), 0);
    let evicted = require_ok(store.evict(id));
    assert_eq!(evicted.allocation_count(), 1);
    assert_eq!(evicted.allocation_bytes(), 64);
    assert_eq!(store.resident_bytes(), 0);
    assert_eq!(store.available_bytes(), 64);
    assert!(store.resident_ids().is_empty());
}

fn kv_runtime(
    kv_bytes: u64,
    reported: u64,
    faults: ReferenceFaultPlan,
) -> (tempfile::TempDir, Runtime<ReferenceDeviceMemory>) {
    let config = SyntheticMoeConfig::tiny();
    let (directory, checkpoint, _) = build_synthetic_checkpoint(&config);
    let plan = require_ok(SyntheticMoeAdapter.build_plan(&config, &checkpoint));
    let capacity = require_ok(
        require_ok(RuntimeDeviceCapacity::new(
            DeviceStoreCapacity::new(65536),
            ActivationStoreCapacity::new(256),
        ))
        .with_kv_caches(KvCacheStoreCapacity::new(kv_bytes)),
    );
    let runtime = require_ok(Runtime::new(
        plan,
        checkpoint,
        HostStoreCapacity::new(65536),
        capacity,
        ReferenceDeviceMemory::with_reported_capacity_and_fault_plan(reported, faults),
    ));
    (directory, runtime)
}

fn memory_events(runtime: &Runtime<ReferenceDeviceMemory>) -> Vec<DeviceMemoryEvent> {
    require_ok(runtime.device_memory().probe().events())
}

fn count_events(
    events: &[DeviceMemoryEvent],
    operation: DeviceMemoryOperation,
    kind: Option<ReleaseKind>,
) -> usize {
    events
        .iter()
        .filter(|event| event.operation() == operation && event.release_kind() == kind)
        .count()
}

fn is_store_error(error: &RuntimeError, check: impl Fn(&KvCacheStoreError) -> bool) -> bool {
    match error {
        RuntimeError::KvCache(failure) => match failure.as_ref() {
            KvCacheFailure::Store { source, .. } => check(source),
            _ => false,
        },
        _ => false,
    }
}

#[test]
fn partition_sum_is_checked_and_the_existing_constructor_has_no_kv_bytes() {
    let base = require_ok(RuntimeDeviceCapacity::new(
        DeviceStoreCapacity::new(24),
        ActivationStoreCapacity::new(8),
    ));
    assert_eq!(base.kv_caches().bytes(), 0);
    assert_eq!(base.total_bytes(), 32);
    let with_kv = require_ok(base.with_kv_caches(KvCacheStoreCapacity::new(64)));
    assert_eq!(with_kv.kv_caches().bytes(), 64);
    assert_eq!(with_kv.weights().bytes(), 24);
    assert_eq!(with_kv.activations().bytes(), 8);
    assert_eq!(with_kv.total_bytes(), 96);
    assert!(matches!(
        base.with_kv_caches(KvCacheStoreCapacity::new(u64::MAX)),
        Err(RuntimeDeviceCapacityError::KvCachePartitionSumOverflow { .. })
    ));
    assert_eq!(RuntimeDeviceCapacity::zero().kv_caches().bytes(), 0);
}

#[test]
fn runtime_rejects_a_kv_partition_that_exceeds_reported_device_memory() {
    let config = SyntheticMoeConfig::tiny();
    let (_directory, checkpoint, _) = build_synthetic_checkpoint(&config);
    let plan = require_ok(SyntheticMoeAdapter.build_plan(&config, &checkpoint));
    let capacity = require_ok(
        require_ok(RuntimeDeviceCapacity::new(
            DeviceStoreCapacity::new(8),
            ActivationStoreCapacity::new(8),
        ))
        .with_kv_caches(KvCacheStoreCapacity::new(1)),
    );
    assert!(matches!(
        Runtime::new(
            plan,
            checkpoint,
            HostStoreCapacity::new(0),
            capacity,
            ReferenceDeviceMemory::with_reported_capacity(16),
        ),
        Err(RuntimeError::DeviceCapacityExceedsReported {
            requested: 17,
            reported: 16,
            ..
        })
    ));
}

#[test]
fn runtime_creates_and_evicts_a_kv_cache_returning_capacity() {
    let (_directory, mut runtime) = kv_runtime(128, 131_072, ReferenceFaultPlan::new());
    let id = require_ok(runtime.create_kv_cache(geometry()));
    assert_eq!(id, KvCacheId::new(1));
    assert_eq!(runtime.kv_cache_store().resident_bytes(), 64);
    assert_eq!(runtime.kv_cache_store().reserved_bytes(), 0);
    match runtime.kv_cache_store().cache(id) {
        Some(cache) => {
            assert_eq!(cache.committed_rows(), 0);
            assert_eq!(cache.geometry(), geometry());
        }
        None => panic!("created cache is not resident"),
    }
    let allocated = memory_events(&runtime)
        .iter()
        .filter(|event| event.operation() == DeviceMemoryOperation::Allocate)
        .map(DeviceMemoryEvent::byte_len)
        .collect::<Vec<_>>();
    assert_eq!(allocated, vec![64]);

    let outcome = require_ok(runtime.evict_kv_cache(id));
    assert_eq!(outcome.cache(), id);
    assert_eq!(outcome.bytes(), 64);
    assert_eq!(runtime.kv_cache_store().resident_bytes(), 0);
    assert_eq!(runtime.kv_cache_store().available_bytes(), 128);
    let events = memory_events(&runtime);
    assert_eq!(
        count_events(
            &events,
            DeviceMemoryOperation::Release,
            Some(ReleaseKind::Explicit)
        ),
        1
    );
    assert_eq!(
        count_events(
            &events,
            DeviceMemoryOperation::Release,
            Some(ReleaseKind::DropFallback)
        ),
        0
    );

    let stale = runtime.evict_kv_cache(id);
    assert!(
        matches!(&stale, Err(error) if is_store_error(error, |source| matches!(
            source,
            KvCacheStoreError::UnknownCache { .. }
        ))),
        "{stale:?}"
    );
    assert_eq!(
        require_ok(runtime.create_kv_cache(geometry())),
        KvCacheId::new(2)
    );
}

#[test]
fn zero_kv_partition_refuses_creation_before_any_allocation() {
    let config = SyntheticMoeConfig::tiny();
    let (_directory, checkpoint, _) = build_synthetic_checkpoint(&config);
    let plan = require_ok(SyntheticMoeAdapter.build_plan(&config, &checkpoint));
    let mut runtime = require_ok(Runtime::new(
        plan,
        checkpoint,
        HostStoreCapacity::new(0),
        require_ok(RuntimeDeviceCapacity::new(
            DeviceStoreCapacity::new(0),
            ActivationStoreCapacity::new(0),
        )),
        ReferenceDeviceMemory::with_reported_capacity(16),
    ));
    let result = runtime.create_kv_cache(geometry());
    assert!(
        matches!(&result, Err(error) if is_store_error(error, |source| matches!(
            source,
            KvCacheStoreError::CapacityExceeded { requested: 64, capacity: 0, .. }
        ))),
        "{result:?}"
    );
    assert!(memory_events(&runtime).is_empty());
}

#[test]
fn invalid_geometry_is_refused_by_the_runtime_before_any_allocation() {
    let (_directory, mut runtime) = kv_runtime(128, 131_072, ReferenceFaultPlan::new());
    let zero = KvCacheGeometry::new(0, KvCacheRole::Key, 4, 0, 2, StoredDType::F32);
    let result = runtime.create_kv_cache(zero);
    assert!(
        matches!(&result, Err(error) if is_store_error(error, |source| matches!(
            source,
            KvCacheStoreError::ZeroGeometry { .. }
        ))),
        "{result:?}"
    );
    assert!(memory_events(&runtime).is_empty());
    assert_eq!(runtime.kv_cache_store().reserved_bytes(), 0);
}

#[test]
fn unsupported_dtype_is_refused_by_the_runtime_before_any_allocation() {
    let (_directory, mut runtime) = kv_runtime(128, 131_072, ReferenceFaultPlan::new());
    for dtype in [StoredDType::F16, StoredDType::Bf16, StoredDType::U8] {
        let candidate = KvCacheGeometry::new(0, KvCacheRole::Value, 4, 2, 2, dtype);
        let result = runtime.create_kv_cache(candidate);
        assert!(
            matches!(&result, Err(error) if is_store_error(error, |source| matches!(
                source,
                KvCacheStoreError::UnsupportedDType { actual } if *actual == dtype
            ))),
            "{result:?}"
        );
        assert!(memory_events(&runtime).is_empty());
        assert_eq!(runtime.kv_cache_store().reserved_bytes(), 0);
    }
}

#[test]
fn failed_allocation_cancels_the_reservation_and_leaves_no_state() {
    let faults = ReferenceFaultPlan::new().fail_allocate_on_call(1);
    let (_directory, mut runtime) = kv_runtime(64, 131_072, faults);
    let result = runtime.create_kv_cache(geometry());
    assert!(
        matches!(
            &result,
            Err(RuntimeError::KvCache(failure))
                if matches!(failure.as_ref(), KvCacheFailure::Allocation { .. })
        ),
        "{result:?}"
    );
    assert_eq!(runtime.kv_cache_store().reserved_bytes(), 0);
    assert_eq!(runtime.kv_cache_store().resident_bytes(), 0);
    assert_eq!(runtime.kv_cache_store().quarantined_bytes(), 0);
    // The released reservation admits the retry; the failed id is never reused.
    assert_eq!(
        require_ok(runtime.create_kv_cache(geometry())),
        KvCacheId::new(2)
    );
}

#[test]
fn failed_explicit_release_quarantines_capacity_and_is_never_repeated() {
    let faults = ReferenceFaultPlan::new().fail_release_on_call(1);
    let (_directory, mut runtime) = kv_runtime(128, 131_072, faults);
    let id = require_ok(runtime.create_kv_cache(geometry()));
    let result = runtime.evict_kv_cache(id);
    assert!(
        matches!(
            &result,
            Err(RuntimeError::KvCache(failure))
                if matches!(failure.as_ref(), KvCacheFailure::Release { .. })
        ),
        "{result:?}"
    );
    assert!(runtime.kv_cache_store().cache(id).is_none());
    assert_eq!(runtime.kv_cache_store().resident_bytes(), 0);
    assert_eq!(runtime.kv_cache_store().quarantined_bytes(), 64);
    assert_eq!(runtime.kv_cache_store().available_bytes(), 64);

    // Capacity shrinks for the life of the runtime: one more cache fits, a second does not.
    require_ok(runtime.create_kv_cache(geometry()));
    let refused = runtime.create_kv_cache(geometry());
    assert!(
        matches!(&refused, Err(error) if is_store_error(error, |source| matches!(
            source,
            KvCacheStoreError::CapacityExceeded { resident: 64, quarantined: 64, capacity: 128, .. }
        ))),
        "{refused:?}"
    );

    let probe = runtime.device_memory().probe();
    let before_drop = require_ok(probe.events());
    let explicit = count_events(
        &before_drop,
        DeviceMemoryOperation::Release,
        Some(ReleaseKind::Explicit),
    );
    // The failed explicit release is recorded without a release kind.
    assert_eq!(explicit, 0);
    assert_eq!(
        count_events(&before_drop, DeviceMemoryOperation::Release, None),
        1
    );
    // The failed allocation received exactly one Drop fallback when evicted.
    assert_eq!(
        count_events(
            &before_drop,
            DeviceMemoryOperation::Release,
            Some(ReleaseKind::DropFallback)
        ),
        1
    );
    drop(runtime);
    let after_drop = require_ok(probe.events());
    // Shutdown releases only the second cache, once, explicitly; nothing is released twice.
    assert_eq!(
        count_events(
            &after_drop,
            DeviceMemoryOperation::Release,
            Some(ReleaseKind::Explicit)
        ),
        1
    );
    assert_eq!(
        count_events(
            &after_drop,
            DeviceMemoryOperation::Release,
            Some(ReleaseKind::DropFallback)
        ),
        1
    );
}

fn embedding_context() -> ExecutionContext {
    ExecutionContext::new(
        ExecutionTraceId::new(7101),
        TokenId::new(3),
        TokenPosition::new(0),
    )
}

fn allocated_ids(probe: &ReferenceMemoryProbe) -> Vec<AllocationSerial> {
    require_ok(probe.events())
        .into_iter()
        .filter(|event| event.operation() == DeviceMemoryOperation::Allocate)
        .filter_map(|event| event.allocation())
        .collect()
}

#[test]
fn shutdown_releases_activations_then_kv_caches_then_weights() {
    let (_directory, mut runtime) = kv_runtime(128, 131_072, ReferenceFaultPlan::new());
    let probe = runtime.device_memory().probe();
    let input = OperationInput::Token {
        execution: embedding_context(),
    };
    let mut activation = Vec::new();
    for action in require_ok(runtime.next_actions(0, Some(input), None)) {
        match action {
            SchedulerAction::Execute { .. } => {
                // Every weight allocation precedes execution; what execution
                // allocates is the activation.
                let before = allocated_ids(&probe);
                require_ok(runtime.execute_embedding_scheduler_action(action));
                activation = allocated_ids(&probe)
                    .into_iter()
                    .filter(|id| !before.contains(id))
                    .collect();
            }
            other => {
                require_ok(runtime.execute_scheduler_action(other));
            }
        }
    }
    assert_eq!(activation.len(), 1);
    let before_cache = allocated_ids(&probe);
    let kv = require_ok(runtime.create_kv_cache(geometry()));
    assert_eq!(kv, KvCacheId::new(1));
    assert!(runtime.activation_store().resident_bytes() > 0);
    let allocated = allocated_ids(&probe);
    let cache = allocated
        .iter()
        .copied()
        .filter(|id| !before_cache.contains(id))
        .collect::<Vec<_>>();
    assert_eq!(cache.len(), 1);
    let mut weights = before_cache
        .into_iter()
        .filter(|id| !activation.contains(id))
        .collect::<Vec<_>>();
    assert!(!weights.is_empty());

    drop(runtime);
    let released = require_ok(probe.events())
        .into_iter()
        .filter(|event| {
            event.operation() == DeviceMemoryOperation::Release
                && event.release_kind() == Some(ReleaseKind::Explicit)
        })
        .filter_map(|event| event.allocation())
        .collect::<Vec<_>>();
    assert_eq!(released.len(), allocated.len());
    assert_eq!(released[0], activation[0]);
    assert_eq!(released[1], cache[0]);
    let mut released_weights = released[2..].to_vec();
    released_weights.sort();
    weights.sort();
    assert_eq!(released_weights, weights);
}

#[test]
fn committing_several_extensions_publishes_all_of_them() {
    let mut store = store(128);
    let first = commit_cache(&mut store);
    let second = commit_cache(&mut store);
    require_ok(store.begin_extension(first, 2));
    require_ok(store.begin_extension(second, 3));
    require_ok(store.commit_extensions(&[first, second]));
    assert_eq!(store.cache(first).map(|c| c.committed_rows()), Some(2));
    assert_eq!(store.cache(second).map(|c| c.committed_rows()), Some(3));
    require_ok(store.begin_extension(first, 1));
    require_ok(store.begin_extension(second, 1));
}

#[test]
fn a_failing_id_commits_nothing_and_leaves_every_extension_pending() {
    let mut store = store(256);
    let first = commit_cache(&mut store);
    let second = commit_cache(&mut store);
    let idle = commit_cache(&mut store);
    require_ok(store.begin_extension(first, 2));
    require_ok(store.begin_extension(second, 3));
    assert!(matches!(
        store.commit_extensions(&[first, second, idle]),
        Err(KvCacheStoreError::MissingExtension { .. })
    ));
    assert!(matches!(
        store.commit_extensions(&[first, second, first]),
        Err(KvCacheStoreError::DuplicateCommit { .. })
    ));
    for (id, rows) in [(first, 0), (second, 0), (idle, 0)] {
        assert_eq!(store.cache(id).map(|c| c.committed_rows()), Some(rows));
    }
    assert_eq!(require_ok(store.commit_extension(first)), 2);
    assert_eq!(require_ok(store.commit_extension(second)), 3);
}

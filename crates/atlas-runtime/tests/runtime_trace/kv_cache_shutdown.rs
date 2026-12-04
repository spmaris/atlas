use atlas_backend_cpu::{ReferenceDeviceMemory, ReferenceFaultPlan};
use atlas_core::StoredDType;
use atlas_models::{
    ModelAdapter,
    synthetic::{SyntheticMoeAdapter, SyntheticMoeConfig},
};
use atlas_runtime::{
    ActivationStoreCapacity, DeviceStoreCapacity, HostStoreCapacity, KvCacheGeometry, KvCacheRole,
    KvCacheStoreCapacity, Runtime, RuntimeDeviceCapacity,
};
use atlas_testkit::forward_fixture::build_synthetic_checkpoint;
use atlas_testkit::ok;

use crate::TEST_LOCK;
use crate::capture::capture;

#[test]
fn a_failed_explicit_kv_release_is_logged_as_uncertain_at_shutdown() {
    let _guard = ok(TEST_LOCK.lock());
    let config = SyntheticMoeConfig::tiny();
    let (_directory, checkpoint, _) = build_synthetic_checkpoint(&config);
    let plan = ok(SyntheticMoeAdapter.build_plan(&config, &checkpoint));
    let capacity = ok(ok(RuntimeDeviceCapacity::new(
        DeviceStoreCapacity::new(65536),
        ActivationStoreCapacity::new(256),
    ))
    .with_kv_caches(KvCacheStoreCapacity::new(128)));
    let mut runtime = ok(Runtime::new(
        plan,
        checkpoint,
        HostStoreCapacity::new(65536),
        capacity,
        // The KV cache is the only allocation, so release call 1 is its own.
        ReferenceDeviceMemory::with_reported_capacity_and_fault_plan(
            131_072,
            ReferenceFaultPlan::new().fail_release_on_call(1),
        ),
    ));
    let geometry = KvCacheGeometry::new(0, KvCacheRole::KeyValue, 4, 2, 2, StoredDType::F32);
    ok(runtime.create_kv_cache(geometry));
    let quarantined_before = runtime.kv_cache_store().quarantined_bytes();

    let ((), events) = capture(|| drop(runtime));

    assert_eq!(quarantined_before, 0);
    let uncertain: Vec<_> = events
        .iter()
        .filter(|e| e.get("phase").map(String::as_str) == Some("shutdown"))
        .collect();
    assert_eq!(uncertain.len(), 1, "{events:?}");
    assert_eq!(
        uncertain[0].get("release").map(String::as_str),
        Some("uncertain")
    );
    assert_eq!(
        uncertain[0].get("unconfirmed_bytes").map(String::as_str),
        Some("64")
    );
    assert_eq!(
        uncertain[0].get("kv_cache_id").map(String::as_str),
        Some("1")
    );
}

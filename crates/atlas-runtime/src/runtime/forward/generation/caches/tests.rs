use super::*;
use crate::{
    ActivationStoreCapacity, DeviceStoreCapacity, HostStoreCapacity, KvCacheGeometry, KvCacheRole,
    KvCacheStoreCapacity, RuntimeDeviceCapacity,
};
use atlas_backend_cpu::ReferenceDeviceMemory;
use atlas_testkit::deepseek_adapter_fixture as adapter_fixture;

use crate::fixture::{self, ok};

const KV_CAPACITY: u64 = 1 << 16;

fn runtime() -> Runtime<ReferenceDeviceMemory> {
    let t = adapter_fixture::adapter_tiny_compressor_only(0x5eed_adab);
    let index = t.index();
    let plan = fixture::attention_model(&index, &t.args, 1);
    ok(Runtime::new(
        plan,
        index,
        HostStoreCapacity::new(1 << 22),
        ok(ok(RuntimeDeviceCapacity::new(
            DeviceStoreCapacity::new(1 << 22),
            ActivationStoreCapacity::new(1 << 18),
        ))
        .with_kv_caches(KvCacheStoreCapacity::new(KV_CAPACITY))),
        ReferenceDeviceMemory::with_reported_capacity(1 << 24),
    ))
}

fn geometry(role: KvCacheRole, rows: u64) -> KvCacheGeometry {
    KvCacheGeometry::new(1, role, rows, 1, 4, StoredDType::F32)
}

fn compressor(rows: u64) -> CompressorGeometries {
    CompressorGeometries {
        pre_pool: geometry(KvCacheRole::KeyAndValuePlanes, rows),
        compressed: Some(geometry(KvCacheRole::KeyValue, 1)),
        ratio: 4,
    }
}

fn layer_plan(indexer: CompressorGeometries) -> LayerPlan {
    LayerPlan {
        layer: 1,
        primary: geometry(KvCacheRole::KeyValue, 4),
        main: Some(compressor(4)),
        indexer: Some(indexer),
        shared: None,
    }
}

fn ids(layer: &LayerCaches) -> Vec<KvCacheId> {
    let mut all = vec![layer.primary];
    for compressor in [layer.main, layer.indexer].into_iter().flatten() {
        all.push(compressor.pre_pool);
        all.extend(compressor.compressed);
    }
    all
}

#[test]
fn a_layer_with_an_indexer_pair_creates_and_evicts_five_caches() {
    let mut r = runtime();
    let plan = layer_plan(compressor(4));
    assert_eq!(plan.geometries().len(), 5);
    let created = ok(r.create_generation_caches(&[plan]));
    let all = ids(&created[0]);
    assert_eq!(all.len(), 5);
    for cache in &all {
        assert!(r.kv_cache_store().cache(*cache).is_some());
    }
    let (first, additional) = r.evict_generation_caches(&created);
    assert!(first.is_none() && additional == 0);
    for cache in &all {
        assert!(r.kv_cache_store().cache(*cache).is_none());
    }
    assert_eq!(r.kv_cache_store().available_bytes(), KV_CAPACITY);
}

#[test]
fn a_failing_indexer_cache_evicts_every_cache_made_before_it() {
    let mut r = runtime();
    let oversized = CompressorGeometries {
        pre_pool: geometry(KvCacheRole::KeyAndValuePlanes, 4),
        compressed: Some(geometry(KvCacheRole::KeyValue, 1 << 20)),
        ratio: 4,
    };
    match r.create_generation_caches(&[layer_plan(oversized)]) {
        Err(GenerationError::CacheCreation {
            layer: 1,
            cleanup: None,
            additional_cleanup_failures: 0,
            ..
        }) => {}
        Err(other) => panic!("unexpected error: {other:?}"),
        Ok(_) => panic!("the oversized cache was created"),
    }
    assert_eq!(r.kv_cache_store().available_bytes(), KV_CAPACITY);
}

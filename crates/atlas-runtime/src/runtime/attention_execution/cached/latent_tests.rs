use super::*;
use crate::{
    ActivationStoreCapacity, DeviceStoreCapacity, HostStoreCapacity, KvCacheGeometry,
    KvCacheStoreCapacity, KvCacheStoreError, KvCacheViewError, RuntimeDeviceCapacity, fixture,
};
use atlas_backend_cpu::ReferenceDeviceMemory;
use atlas_core::{ExecutionTraceId, StoredDType, TokenId, TokenPosition};
use fixture::{ok, tiny};

fn context(position: u64) -> ExecutionContext {
    ExecutionContext::new(
        ExecutionTraceId::new(6252),
        TokenId::new(0),
        TokenPosition::new(position),
    )
}

#[test]
fn compressed_latent_attention_with_a_kv_cache_is_refused_without_side_effects() {
    let t = tiny(0x5eed_1a7e);
    let index = t.index();
    let plan = fixture::attention_model(&index, &t.args, 1);
    let mut r = ok(Runtime::new(
        plan,
        index,
        HostStoreCapacity::new(1 << 22),
        ok(ok(RuntimeDeviceCapacity::new(
            DeviceStoreCapacity::new(1 << 22),
            ActivationStoreCapacity::new(1 << 16),
        ))
        .with_kv_caches(KvCacheStoreCapacity::new(1 << 12))),
        ReferenceDeviceMemory::with_reported_capacity_and_fault_plan(
            1 << 24,
            atlas_backend_cpu::ReferenceFaultPlan::new(),
        ),
    ));
    let mut input = None;
    for action in ok(r.next_actions(
        0,
        Some(OperationInput::Token {
            execution: context(0),
        }),
        None,
    )) {
        if let SchedulerActionOutcome::Executed { activation, .. } =
            ok(r.execute_embedding_scheduler_action(action))
        {
            input = Some(activation);
        }
    }
    let input = match input {
        Some(v) => v,
        None => panic!("the embedding produced no activation"),
    };
    let kv = ok(r.create_kv_cache(KvCacheGeometry::new(
        1,
        KvCacheRole::KeyAndValuePlanes,
        2,
        1,
        2,
        StoredDType::F32,
    )));
    let events = ok(r.device_memory.probe().timeline()).len();
    let (resident, reserved) = (
        r.activation_store.resident_bytes(),
        r.activation_store.reserved_bytes(),
    );
    let (kv_resident, kv_reserved) = (
        r.kv_cache_store.resident_bytes(),
        r.kv_cache_store.reserved_bytes(),
    );
    let action = SchedulerAction::Execute {
        operation_index: 1,
        input: OperationInput::ActivationWithKvCache {
            execution: context(0),
            activation: input,
            kv_cache: kv,
        },
    };
    match r.execute_attention_scheduler_action(action) {
        Err(RuntimeError::KvAttention(error)) => assert!(
            matches!(*error, KvAttentionError::LatentUnsupported { operation: 1 }),
            "{error:?}"
        ),
        other => panic!("expected LatentUnsupported, got {other:?}"),
    }
    assert_eq!(ok(r.device_memory.probe().timeline()).len(), events);
    assert_eq!(r.activation_store.resident_bytes(), resident);
    assert_eq!(r.activation_store.reserved_bytes(), reserved);
    assert_eq!(r.kv_cache_store.resident_bytes(), kv_resident);
    assert_eq!(r.kv_cache_store.reserved_bytes(), kv_reserved);
    assert_eq!(
        r.kv_cache_store.cache(kv).map(|c| c.committed_rows()),
        Some(0)
    );
    assert!(matches!(
        r.kv_cache_store.extension_view_mut(kv),
        Err(KvCacheViewError::Store(
            KvCacheStoreError::MissingExtension { .. }
        ))
    ));
}

use super::*;
use crate::{
    ActivationStoreCapacity, DeviceStoreCapacity, HostStoreCapacity, KvCacheGeometry, KvCacheRole,
    KvCacheStoreCapacity, RuntimeDeviceCapacity,
};
use atlas_backend_cpu::ReferenceDeviceMemory;
use atlas_core::{ExecutionTraceId, StoredDType, TokenId, TokenPosition};
use atlas_testkit::deepseek_adapter_fixture as adapter_fixture;

use crate::fixture::{self, ok};

const RATIO: u64 = 8;

fn context(position: u64) -> ExecutionContext {
    ExecutionContext::new(
        ExecutionTraceId::new(6331),
        TokenId::new(0),
        TokenPosition::new(position),
    )
}

#[test]
fn a_commit_failure_leaves_the_three_caches_at_the_same_rows() {
    let t = adapter_fixture::adapter_tiny_compressor_only(0x5eed_adab);
    let index = t.index();
    let plan = fixture::attention_model(&index, &t.args, 1);
    let mut r: Runtime<ReferenceDeviceMemory> = ok(Runtime::new(
        plan,
        index,
        HostStoreCapacity::new(1 << 22),
        ok(ok(RuntimeDeviceCapacity::new(
            DeviceStoreCapacity::new(1 << 22),
            ActivationStoreCapacity::new(1 << 18),
        ))
        .with_kv_caches(KvCacheStoreCapacity::new(1 << 16))),
        ReferenceDeviceMemory::with_reported_capacity(1 << 24),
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
    for action in ok(r.next_actions(
        1,
        Some(OperationInput::Activation {
            execution: context(0),
            activation: input,
        }),
        None,
    )) {
        if !matches!(action, SchedulerAction::Execute { .. }) {
            ok(r.execute_attention_scheduler_action(action));
        }
    }
    let width = t.args.head_dim as u64;
    let mut make = |role, rows| {
        ok(r.create_kv_cache(KvCacheGeometry::new(
            1,
            role,
            rows,
            1,
            width,
            StoredDType::F32,
        )))
    };
    let window = make(KvCacheRole::KeyValue, 16);
    let pre_pool = make(KvCacheRole::KeyAndValuePlanes, 16);
    let compressed = make(KvCacheRole::KeyValue, 2);
    let step = |r: &mut Runtime<ReferenceDeviceMemory>, position| {
        r.execute_attention_scheduler_action(SchedulerAction::Execute {
            operation_index: 1,
            input: OperationInput::ActivationWithKvCaches {
                execution: context(position),
                activation: input,
                window,
                pre_pool,
                compressed: Some(compressed),
            },
        })
    };
    for position in 0..RATIO - 1 {
        ok(step(&mut r, position));
    }
    let resident = r.activation_store.resident_bytes();
    r.kv_cache_store.fail_next_commit_extension_for_test();
    assert!(matches!(
        step(&mut r, RATIO - 1),
        Err(RuntimeError::KvAttention(error)) if matches!(*error, KvAttentionError::Commit { .. })
    ));
    for (cache, rows) in [(window, 7), (pre_pool, 7), (compressed, 0)] {
        assert_eq!(
            r.kv_cache_store.cache(cache).map(|c| c.committed_rows()),
            Some(rows)
        );
        assert!(r.kv_cache_store.extension_view_mut(cache).is_err());
    }
    assert_eq!(r.activation_store.resident_bytes(), resident);
    ok(step(&mut r, RATIO - 1));
    for (cache, rows) in [(window, 8), (pre_pool, 8), (compressed, 1)] {
        assert_eq!(
            r.kv_cache_store.cache(cache).map(|c| c.committed_rows()),
            Some(rows)
        );
    }
}

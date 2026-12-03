use atlas_backend_cpu::ReferenceDeviceMemory;
use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_core::{
    ExecutionContext, ExecutionTraceId, ModelPlan, StoredDType, TensorId, TensorRole, TensorSpec,
    TokenId, TokenPosition, WeightGroup, WeightGroupId, WeightGroupKind, WeightGroupMember,
};
use atlas_runtime::{
    ActivationStoreCapacity, DeviceStoreCapacity, HostStoreCapacity, Runtime,
    RuntimeDeviceCapacity, SchedulerAction,
};

use crate::TEST_LOCK;

fn require_ok<T, E: std::fmt::Debug>(result: Result<T, E>) -> T {
    match result {
        Ok(value) => value,
        Err(error) => panic!("unexpected error: {error:?}"),
    }
}

fn ensure_host(group: WeightGroupId) -> SchedulerAction {
    SchedulerAction::EnsureHost {
        group,
        operation_index: 0,
        execution: ExecutionContext::new(
            ExecutionTraceId::new(1),
            TokenId::new(0),
            TokenPosition::new(0),
        ),
    }
}

#[test]
fn an_evicted_groups_buffer_supplies_the_next_load_and_the_pool_stays_bounded() {
    let _guard = require_ok(TEST_LOCK.lock());
    let first_tensor = TensorId::from_name("first");
    let second_tensor = TensorId::from_name("second");
    let (first_group, second_group) = (WeightGroupId::new(51), WeightGroupId::new(52));
    let plan = require_ok(ModelPlan::new(
        "pool",
        vec![
            TensorSpec::new(first_tensor, "first", vec![3], StoredDType::U8, None),
            TensorSpec::new(second_tensor, "second", vec![3], StoredDType::U8, None),
        ],
        vec![
            WeightGroup::new(
                first_group,
                WeightGroupKind::Embedding,
                vec![WeightGroupMember::new(first_tensor, TensorRole::Weight)],
            ),
            WeightGroup::new(
                second_group,
                WeightGroupKind::LanguageModelHead,
                vec![WeightGroupMember::new(second_tensor, TensorRole::Weight)],
            ),
        ],
        Vec::new(),
    ));
    let directory = require_ok(tempfile::tempdir());
    let header = r#"{"first":{"dtype":"U8","shape":[3],"data_offsets":[0,3]},"second":{"dtype":"U8","shape":[3],"data_offsets":[3,6]}}"#;
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(header.as_bytes());
    file.extend_from_slice(&[1, 2, 3, 4, 5, 6]);
    let path = directory.path().join("model.safetensors");
    require_ok(std::fs::write(&path, file));
    let index = require_ok(CheckpointIndex::open(CheckpointSource::SingleFile(path)));
    let capacity = require_ok(RuntimeDeviceCapacity::new(
        DeviceStoreCapacity::new(0),
        ActivationStoreCapacity::new(0),
    ));
    let mut runtime = require_ok(Runtime::new(
        plan,
        index,
        HostStoreCapacity::new(6),
        capacity,
        ReferenceDeviceMemory::new(),
    ));

    require_ok(runtime.execute_scheduler_action(ensure_host(first_group)));
    assert_eq!(runtime.payload_buffers_recycled(), 0);
    assert_eq!(runtime.payload_pool_bytes(), 0);

    require_ok(runtime.evict_host_group(first_group));
    let pooled = runtime.payload_pool_bytes();
    assert!(pooled > 0, "eviction must hand its buffer to the pool");
    assert!(pooled <= 16 * 14 * 1024 * 1024);

    require_ok(runtime.execute_scheduler_action(ensure_host(second_group)));
    assert_eq!(runtime.payload_buffers_recycled(), 1);
    assert_eq!(runtime.payload_pool_bytes(), 0);
    let loaded = require_ok(
        runtime
            .host_store()
            .tensor(second_group, second_tensor)
            .ok_or("missing second tensor"),
    );
    assert_eq!(loaded.bytes(), &[4, 5, 6]);
}

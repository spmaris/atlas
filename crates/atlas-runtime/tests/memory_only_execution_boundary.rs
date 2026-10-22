use std::fs;

use atlas_backends::{
    BackendError, DeviceInfo, DeviceMemoryBackend, ReferenceAllocation, ReferenceDeviceMemory,
};
use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_core::{
    ModelPlan, Operation, OperationKind, StoredDType, TensorId, TensorRole, TensorSpec, TokenId,
    WeightGroup, WeightGroupId, WeightGroupKind, WeightGroupMember,
};
use atlas_runtime::{
    ActivationStoreCapacity, DeviceStoreCapacity, HostStoreCapacity, OperationInput, Runtime,
    RuntimeDeviceCapacity, RuntimeError, SchedulerAction, SchedulerActionOutcome,
};

struct MemoryOnlyBackend {
    inner: ReferenceDeviceMemory,
}

impl DeviceMemoryBackend for MemoryOnlyBackend {
    type Allocation = ReferenceAllocation;

    fn device(&self) -> &DeviceInfo {
        self.inner.device()
    }

    fn allocate_device_bytes(&mut self, byte_len: u64) -> Result<Self::Allocation, BackendError> {
        self.inner.allocate_device_bytes(byte_len)
    }

    fn populate_device_allocation_from_host(
        &mut self,
        allocation: &mut Self::Allocation,
        destination_offset: u64,
        source: &[u8],
    ) -> Result<(), BackendError> {
        self.inner
            .populate_device_allocation_from_host(allocation, destination_offset, source)
    }

    fn synchronize_device_transfers(&mut self) -> Result<(), BackendError> {
        self.inner.synchronize_device_transfers()
    }

    fn release_device_allocation(
        &mut self,
        allocation: &mut Self::Allocation,
    ) -> Result<(), BackendError> {
        self.inner.release_device_allocation(allocation)
    }
}

fn require_ok<T, E: std::fmt::Debug>(result: Result<T, E>) -> T {
    match result {
        Ok(value) => value,
        Err(error) => panic!("unexpected error: {error:?}"),
    }
}

#[test]
fn memory_only_backend_stages_weights_and_rejects_only_numerical_execute() {
    let directory = require_ok(tempfile::tempdir());
    let path = directory.path().join("embedding.safetensors");
    let header = br#"{"embedding.weight":{"dtype":"F32","shape":[1,2],"data_offsets":[0,8]}}"#;
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header);
    bytes.extend_from_slice(&[0_u8; 8]);
    require_ok(fs::write(&path, bytes));
    let checkpoint = require_ok(CheckpointIndex::open(CheckpointSource::SingleFile(path)));
    let tensor = TensorId::from_name("embedding.weight");
    let group = WeightGroupId::new(31);
    let plan = require_ok(ModelPlan::new(
        "memory-only-boundary",
        vec![TensorSpec::new(
            tensor,
            "embedding.weight",
            vec![1, 2],
            StoredDType::F32,
            None,
        )],
        vec![WeightGroup::new(
            group,
            WeightGroupKind::Embedding,
            vec![WeightGroupMember::new(tensor, TensorRole::Weight)],
        )],
        vec![Operation::new(OperationKind::Embedding, vec![group])],
    ));
    let capacity = require_ok(RuntimeDeviceCapacity::new(
        DeviceStoreCapacity::new(8),
        ActivationStoreCapacity::new(8),
    ));
    let inner = ReferenceDeviceMemory::with_reported_capacity(16);
    let probe = inner.probe();
    let mut runtime = require_ok(Runtime::new(
        plan,
        checkpoint,
        HostStoreCapacity::new(8),
        capacity,
        MemoryOnlyBackend { inner },
    ));

    assert_eq!(
        require_ok(
            runtime.execute_scheduler_action(SchedulerAction::EnsureHost {
                group,
                operation_index: 0,
                execution: atlas_core::ExecutionContext::new(
                    atlas_core::ExecutionTraceId::new(1),
                    atlas_core::TokenId::new(0),
                    atlas_core::TokenPosition::new(0)
                )
            })
        ),
        SchedulerActionOutcome::HostLoaded { group, bytes: 8 }
    );
    assert_eq!(
        require_ok(
            runtime.execute_scheduler_action(SchedulerAction::EnsureDevice {
                group,
                operation_index: 0,
                execution: atlas_core::ExecutionContext::new(
                    atlas_core::ExecutionTraceId::new(1),
                    atlas_core::TokenId::new(0),
                    atlas_core::TokenPosition::new(0)
                )
            })
        ),
        SchedulerActionOutcome::DeviceLoaded { group, bytes: 8 }
    );
    let before_execute = require_ok(probe.timeline()).len();

    assert!(matches!(
        runtime.execute_scheduler_action(SchedulerAction::Execute {
            operation_index: 0,
            input: OperationInput::Token {
                execution: atlas_core::ExecutionContext::new(
                    atlas_core::ExecutionTraceId::new(1),
                    TokenId::new(0),
                    atlas_core::TokenPosition::new(0)
                )
            },
        }),
        Err(RuntimeError::EmbeddingExecutionBackendRequired { operation: 0 })
    ));
    assert_eq!(require_ok(probe.timeline()).len(), before_execute);
    assert!(runtime.host_store().group(group).is_some());
    assert!(runtime.device_store().group(group).is_some());
}

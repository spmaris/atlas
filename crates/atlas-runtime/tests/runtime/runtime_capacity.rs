use std::fs;

use atlas_backend_cpu::ReferenceDeviceMemory;
use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_core::ModelPlan;
use atlas_runtime::{
    ActivationStoreCapacity, DeviceStoreCapacity, HostStoreCapacity, Runtime,
    RuntimeDeviceCapacity, RuntimeDeviceCapacityError, RuntimeError,
};

#[test]
fn runtime_device_capacity_checks_partition_sum() {
    let capacity = match RuntimeDeviceCapacity::new(
        DeviceStoreCapacity::new(24),
        ActivationStoreCapacity::new(8),
    ) {
        Ok(value) => value,
        Err(error) => panic!("unexpected capacity error: {error:?}"),
    };
    assert_eq!(capacity.weights().bytes(), 24);
    assert_eq!(capacity.activations().bytes(), 8);
    assert_eq!(capacity.total_bytes(), 32);

    assert!(matches!(
        RuntimeDeviceCapacity::new(
            DeviceStoreCapacity::new(u64::MAX),
            ActivationStoreCapacity::new(1),
        ),
        Err(RuntimeDeviceCapacityError::PartitionSumOverflow {
            weights: u64::MAX,
            activations: 1,
        })
    ));
}

#[test]
fn runtime_rejects_partitions_exceeding_reported_device_memory() {
    let directory = match tempfile::tempdir() {
        Ok(value) => value,
        Err(error) => panic!("temporary directory failed: {error:?}"),
    };
    let path = directory.path().join("empty.safetensors");
    let header = b"{}";
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header);
    if let Err(error) = fs::write(&path, bytes) {
        panic!("checkpoint write failed: {error:?}");
    }
    let checkpoint = match CheckpointIndex::open(CheckpointSource::SingleFile(path)) {
        Ok(value) => value,
        Err(error) => panic!("checkpoint open failed: {error:?}"),
    };
    let plan = match ModelPlan::new("empty", Vec::new(), Vec::new(), Vec::new()) {
        Ok(value) => value,
        Err(error) => panic!("empty plan failed: {error:?}"),
    };
    let capacity = match RuntimeDeviceCapacity::new(
        DeviceStoreCapacity::new(8),
        ActivationStoreCapacity::new(8),
    ) {
        Ok(value) => value,
        Err(error) => panic!("capacity construction failed: {error:?}"),
    };

    assert!(matches!(
        Runtime::new(
            plan,
            checkpoint,
            HostStoreCapacity::new(0),
            capacity,
            ReferenceDeviceMemory::with_reported_capacity(15),
        ),
        Err(RuntimeError::DeviceCapacityExceedsReported {
            requested: 16,
            reported: 15,
            ..
        })
    ));
}

#![cfg(feature = "rocm")]

use atlas_backends::{
    BackendError, BackendKind, DeviceAllocation, DeviceDiscovery, DeviceId, DeviceMemoryBackend,
    DeviceSelection, RocmBackend, RocmDeviceMemory, select_device,
};

fn require_ok<T, E: std::fmt::Debug>(result: Result<T, E>) -> T {
    match result {
        Ok(value) => value,
        Err(error) => panic!("unexpected error: {error:?}"),
    }
}

/// Pinned rather than automatic so a multi-GPU machine cannot silently verify a
/// different device than the one being reported. Override with
/// `ATLAS_ROCM_TEST_ORDINAL`.
fn intended_rocm_device() -> DeviceId {
    let ordinal = match std::env::var("ATLAS_ROCM_TEST_ORDINAL") {
        Ok(value) => match value.parse::<u32>() {
            Ok(parsed) => parsed,
            Err(error) => {
                panic!("ATLAS_ROCM_TEST_ORDINAL {value:?} is not a device ordinal: {error:?}")
            }
        },
        Err(_) => 0,
    };
    DeviceId::new(BackendKind::Rocm, ordinal)
}

#[ignore = "requires an accessible ROCm device and /dev/kfd"]
#[test]
fn rocm_tiny_allocation_h2d_readback_and_release() {
    let devices = require_ok(RocmBackend::new().enumerate_devices());
    let intended = intended_rocm_device();
    let device = require_ok(select_device(&devices, DeviceSelection::Exact(intended)));
    assert_eq!(device.id(), intended);
    assert_eq!(device.backend(), BackendKind::Rocm);
    println!(
        "rocm smoke device: backend=rocm ordinal={} name={} architecture={} total_memory={}",
        device.ordinal(),
        device.name(),
        device.architecture().unwrap_or("-"),
        device.total_memory()
    );

    let mut memory = require_ok(RocmDeviceMemory::open(device));
    let mut allocation = require_ok(memory.allocate_device_bytes(32));
    assert_eq!(allocation.byte_len(), 32);
    assert!(!allocation.is_released());

    let source: Vec<u8> = (1..=32_u8).collect();
    require_ok(memory.populate_device_allocation_from_host(&mut allocation, 0, &source));
    require_ok(memory.synchronize_device_transfers());

    let read_back = require_ok(memory.read_allocation_bytes(&allocation, 0, 32));
    assert_eq!(read_back, source);
    println!(
        "rocm smoke transfer: bytes=32 first={} last={}",
        read_back[0], read_back[31]
    );

    require_ok(memory.release_device_allocation(&mut allocation));

    assert!(allocation.is_released());
    assert!(matches!(
        memory.populate_device_allocation_from_host(&mut allocation, 0, &source),
        Err(BackendError::AllocationAlreadyReleased { .. })
    ));
    assert!(matches!(
        memory.read_allocation_bytes(&allocation, 0, 32),
        Err(BackendError::AllocationAlreadyReleased { .. })
    ));
    assert!(matches!(
        memory.release_device_allocation(&mut allocation),
        Err(BackendError::AllocationAlreadyReleased { .. })
    ));

    drop(allocation);
}

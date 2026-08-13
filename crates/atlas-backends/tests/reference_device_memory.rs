use atlas_backends::{
    AllocationSerial, BackendError, BackendKind, DeviceAllocation, DeviceKind, DeviceMemoryBackend,
    DeviceMemoryEvent, DeviceMemoryOperation, DeviceMemoryOutcome, ReferenceDeviceMemory,
    ReferenceFaultPlan, ReferenceMemoryProbe, ReleaseKind,
};

fn require_ok<T, E: std::fmt::Debug>(result: Result<T, E>) -> T {
    match result {
        Ok(value) => value,
        Err(error) => panic!("unexpected error: {error:?}"),
    }
}

fn operations(probe: &ReferenceMemoryProbe) -> Vec<DeviceMemoryOperation> {
    require_ok(probe.operations())
}

fn releases_for(probe: &ReferenceMemoryProbe, allocation: AllocationSerial) -> Vec<ReleaseKind> {
    let events: Vec<DeviceMemoryEvent> = require_ok(probe.events());
    events
        .iter()
        .filter(|event| {
            event.operation() == DeviceMemoryOperation::Release
                && event.allocation() == Some(allocation)
                && event.outcome() == DeviceMemoryOutcome::Completed
        })
        .filter_map(DeviceMemoryEvent::release_kind)
        .collect()
}

#[test]
fn reference_memory_is_explicitly_host_backed_and_not_a_gpu() {
    let memory = ReferenceDeviceMemory::new();

    let device = memory.device();
    assert_eq!(device.backend(), BackendKind::Cpu);
    assert_eq!(device.kind(), DeviceKind::Cpu);
    assert!(!device.is_integrated());
    assert_eq!(device.architecture(), None);
    assert_eq!(device.total_memory(), 0);
    assert!(device.name().contains("reference"));
}

#[test]
fn reference_allocation_populates_exact_bytes_at_checked_offsets() {
    let mut memory = ReferenceDeviceMemory::new();
    let mut allocation = require_ok(memory.allocate_device_bytes(8));

    require_ok(memory.populate_device_allocation_from_host(&mut allocation, 0, &[1, 2, 3]));
    require_ok(memory.populate_device_allocation_from_host(&mut allocation, 3, &[4, 5, 6, 7, 8]));

    assert_eq!(
        require_ok(memory.read_allocation_bytes(&allocation, 0, 8)),
        vec![1, 2, 3, 4, 5, 6, 7, 8]
    );
    assert_eq!(
        require_ok(memory.read_allocation_bytes(&allocation, 3, 2)),
        vec![4, 5]
    );

    assert!(matches!(
        memory.populate_device_allocation_from_host(&mut allocation, 6, &[0, 0, 0, 0]),
        Err(BackendError::DeviceSpanOutOfBounds {
            offset: 6,
            length: 4,
            byte_len: 8,
        })
    ));
    assert!(matches!(
        memory.populate_device_allocation_from_host(&mut allocation, u64::MAX, &[0]),
        Err(BackendError::DeviceSpanOverflow {
            offset: u64::MAX,
            length: 1,
        })
    ));
    assert_eq!(
        require_ok(memory.read_allocation_bytes(&allocation, 0, 8)),
        vec![1, 2, 3, 4, 5, 6, 7, 8]
    );
}

#[test]
fn reference_records_allocate_populate_synchronize_release_order() {
    let mut memory = ReferenceDeviceMemory::new();
    let probe = memory.probe();
    let mut allocation = require_ok(memory.allocate_device_bytes(4));
    require_ok(memory.populate_device_allocation_from_host(&mut allocation, 0, &[1, 2, 3, 4]));
    require_ok(memory.synchronize_device_transfers());
    require_ok(memory.release_device_allocation(&mut allocation));

    assert_eq!(
        operations(&probe),
        vec![
            DeviceMemoryOperation::Allocate,
            DeviceMemoryOperation::PopulateFromHost,
            DeviceMemoryOperation::Synchronize,
            DeviceMemoryOperation::Release,
        ]
    );
}

#[test]
fn reference_fault_plan_fails_only_the_selected_call() {
    let mut memory =
        ReferenceDeviceMemory::with_fault_plan(ReferenceFaultPlan::new().fail_allocate_on_call(2));

    let first = require_ok(memory.allocate_device_bytes(4));
    let second = memory.allocate_device_bytes(4);
    let third = require_ok(memory.allocate_device_bytes(4));

    assert!(matches!(
        second,
        Err(BackendError::ReferenceMemoryFault {
            operation: DeviceMemoryOperation::Allocate,
            call: 2,
        })
    ));
    assert_eq!(first.byte_len(), 4);
    assert_eq!(third.byte_len(), 4);

    let mut populate =
        ReferenceDeviceMemory::with_fault_plan(ReferenceFaultPlan::new().fail_populate_on_call(2));
    let mut allocation = require_ok(populate.allocate_device_bytes(4));
    require_ok(populate.populate_device_allocation_from_host(&mut allocation, 0, &[1]));
    assert!(matches!(
        populate.populate_device_allocation_from_host(&mut allocation, 1, &[2]),
        Err(BackendError::ReferenceMemoryFault {
            operation: DeviceMemoryOperation::PopulateFromHost,
            call: 2,
        })
    ));
    require_ok(populate.populate_device_allocation_from_host(&mut allocation, 2, &[3]));

    let mut synchronize = ReferenceDeviceMemory::with_fault_plan(
        ReferenceFaultPlan::new().fail_synchronize_on_call(1),
    );
    assert!(matches!(
        synchronize.synchronize_device_transfers(),
        Err(BackendError::ReferenceMemoryFault {
            operation: DeviceMemoryOperation::Synchronize,
            call: 1,
        })
    ));
    require_ok(synchronize.synchronize_device_transfers());
}

#[test]
fn reference_release_invalidates_the_allocation() {
    let mut memory = ReferenceDeviceMemory::new();
    let mut allocation = require_ok(memory.allocate_device_bytes(4));
    assert!(!allocation.is_released());

    require_ok(memory.release_device_allocation(&mut allocation));

    assert!(allocation.is_released());
    assert!(matches!(
        memory.populate_device_allocation_from_host(&mut allocation, 0, &[1]),
        Err(BackendError::AllocationAlreadyReleased { .. })
    ));
    assert!(matches!(
        memory.read_allocation_bytes(&allocation, 0, 4),
        Err(BackendError::AllocationAlreadyReleased { .. })
    ));
    assert!(matches!(
        memory.release_device_allocation(&mut allocation),
        Err(BackendError::AllocationAlreadyReleased { .. })
    ));
}

#[test]
fn explicit_release_followed_by_drop_does_not_release_twice() {
    let mut memory = ReferenceDeviceMemory::new();
    let probe = memory.probe();
    let mut allocation = require_ok(memory.allocate_device_bytes(4));
    let serial = allocation.serial();

    require_ok(memory.release_device_allocation(&mut allocation));
    drop(allocation);

    assert_eq!(releases_for(&probe, serial), vec![ReleaseKind::Explicit]);
}

#[test]
fn failed_explicit_release_is_followed_by_one_drop_fallback() {
    let mut memory =
        ReferenceDeviceMemory::with_fault_plan(ReferenceFaultPlan::new().fail_release_on_call(1));
    let probe = memory.probe();
    let mut allocation = require_ok(memory.allocate_device_bytes(4));
    let serial = allocation.serial();

    assert!(matches!(
        memory.release_device_allocation(&mut allocation),
        Err(BackendError::ReferenceMemoryFault {
            operation: DeviceMemoryOperation::Release,
            call: 1,
        })
    ));
    // A failed explicit release must leave the resource live so exactly one
    // fallback remains owed.
    assert!(!allocation.is_released());
    assert_eq!(releases_for(&probe, serial), Vec::new());

    drop(allocation);

    assert_eq!(
        releases_for(&probe, serial),
        vec![ReleaseKind::DropFallback]
    );
}

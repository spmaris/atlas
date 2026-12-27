use atlas_backend::*;
use atlas_backend_cpu::*;
use atlas_testkit::ok;

fn filled(b: &mut ReferenceDeviceMemory, data: &[u8]) -> ReferenceAllocation {
    let mut allocation = ok(b.allocate_device_bytes(data.len() as u64));
    ok(b.populate_device_allocation_from_host(&mut allocation, 0, data));
    allocation
}

#[test]
fn any_byte_span_comes_to_the_host_unchanged() {
    let mut b = ReferenceDeviceMemory::new();
    let data: Vec<u8> = (0..=255).collect();
    let a = filled(&mut b, &data);
    let mut out = [0_u8; 101];
    ok(b.copy_device_bytes_to_host(ok(DeviceAllocationView::new(&a, 7, 101)), &mut out));
    assert_eq!(out[..], data[7..108]);
}

#[test]
fn a_destination_of_another_length_is_refused_and_a_fault_is_reported_once() {
    let mut b = ReferenceDeviceMemory::with_fault_plan(
        ReferenceFaultPlan::new().fail_copy_to_host_on_call(1),
    );
    let a = filled(&mut b, &[1, 2, 3, 4]);
    for length in [0, 3, 5] {
        let mut out = vec![9_u8; length];
        assert!(matches!(
            b.copy_device_bytes_to_host(ok(DeviceAllocationView::new(&a, 0, 4)), &mut out),
            Err(BackendError::HostCopyLength { source_bytes: 4, destination_bytes }) if destination_bytes == length
        ));
        assert!(out.iter().all(|byte| *byte == 9));
    }
    let mut out = [0_u8; 4];
    assert!(matches!(
        b.copy_device_bytes_to_host(ok(DeviceAllocationView::new(&a, 0, 4)), &mut out),
        Err(BackendError::ReferenceMemoryFault {
            operation: DeviceMemoryOperation::CopyToHost,
            call: 1
        })
    ));
    ok(b.copy_device_bytes_to_host(ok(DeviceAllocationView::new(&a, 0, 4)), &mut out));
    assert_eq!(out, [1, 2, 3, 4]);
}

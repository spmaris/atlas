use crate::support::*;
use atlas_backend::*;
use atlas_backend_cpu::*;

fn pattern(count: usize, seed: u8) -> Vec<u8> {
    (0..count)
        .map(|i| (i as u8).wrapping_mul(37).wrapping_add(seed))
        .collect()
}

#[test]
fn copies_exact_bytes() {
    for length in [1_usize, 3, 4, 17, 2048] {
        let mut b = ReferenceDeviceMemory::new();
        let data = pattern(length, 5);
        let source = allocation(&mut b, &data);
        let mut destination = allocation(&mut b, &vec![0xaa; length]);
        ok(b.execute_device_copy(
            ok(DeviceAllocationView::new(&source, 0, length as u64)),
            ok(DeviceAllocationViewMut::new(
                &mut destination,
                0,
                length as u64,
            )),
        ));
        ok(b.synchronize_device_copy());
        assert_eq!(
            ok(b.read_allocation_bytes(&destination, 0, length as u64)),
            data
        );
        assert_eq!(ok(b.read_allocation_bytes(&source, 0, length as u64)), data);
    }
}

#[test]
fn offsets_are_respected_and_neighbours_are_untouched() {
    let mut b = ReferenceDeviceMemory::new();
    let data = pattern(64, 9);
    let source = allocation(&mut b, &data);
    let mut destination = allocation(&mut b, &[0xaa; 100]);
    ok(b.execute_device_copy(
        ok(DeviceAllocationView::new(&source, 7, 21)),
        ok(DeviceAllocationViewMut::new(&mut destination, 33, 21)),
    ));
    ok(b.synchronize_device_copy());
    let mut expected = vec![0xaa_u8; 100];
    expected[33..54].copy_from_slice(&data[7..28]);
    assert_eq!(ok(b.read_allocation_bytes(&destination, 0, 100)), expected);
    assert_eq!(ok(b.read_allocation_bytes(&source, 0, 64)), data);
}

#[test]
fn every_refusal_happens_before_writing() {
    let mut b = ReferenceDeviceMemory::new();
    let source = allocation(&mut b, &pattern(32, 1));
    let mut destination = allocation(&mut b, &[0xaa; 32]);
    let result = b.execute_device_copy(
        ok(DeviceAllocationView::new(&source, 0, 0)),
        ok(DeviceAllocationViewMut::new(&mut destination, 0, 0)),
    );
    assert!(
        matches!(
            result,
            Err(BackendError::NumericalGeometry {
                primitive: NumericalPrimitive::DeviceCopy,
                reason: NumericalGeometryFailure::ZeroDimension,
            })
        ),
        "{result:?}"
    );
    for (source_length, destination_length) in [(8, 16), (16, 8), (1, 32), (32, 1)] {
        let result = b.execute_device_copy(
            ok(DeviceAllocationView::new(&source, 0, source_length)),
            ok(DeviceAllocationViewMut::new(
                &mut destination,
                0,
                destination_length,
            )),
        );
        assert!(
            matches!(
                result,
                Err(BackendError::NumericalSpan {
                    expected,
                    actual,
                    ..
                }) if expected == source_length && actual == destination_length
            ),
            "{source_length} {destination_length}: {result:?}"
        );
    }
    assert_eq!(ok(b.read_allocation_bytes(&destination, 0, 32)), [0xaa; 32]);
}

#[test]
fn a_foreign_device_operand_is_refused_before_writing() {
    let mut b = ReferenceDeviceMemory::new();
    let mut other = ReferenceDeviceMemory::with_reported_capacity_on_ordinal(1, 256);
    let local = allocation(&mut b, &[1; 16]);
    let foreign = allocation(&mut other, &[2; 16]);
    let mut local_destination = allocation(&mut b, &[0xaa; 16]);
    let mut foreign_destination = allocation(&mut other, &[0xaa; 16]);
    let result = b.execute_device_copy(
        ok(DeviceAllocationView::new(&foreign, 0, 16)),
        ok(DeviceAllocationViewMut::new(&mut local_destination, 0, 16)),
    );
    assert!(
        matches!(result, Err(BackendError::AllocationDeviceMismatch { .. })),
        "{result:?}"
    );
    let result = b.execute_device_copy(
        ok(DeviceAllocationView::new(&local, 0, 16)),
        ok(DeviceAllocationViewMut::new(
            &mut foreign_destination,
            0,
            16,
        )),
    );
    assert!(
        matches!(result, Err(BackendError::AllocationDeviceMismatch { .. })),
        "{result:?}"
    );
    assert_eq!(
        ok(b.read_allocation_bytes(&local_destination, 0, 16)),
        [0xaa; 16]
    );
}

#[test]
fn injected_execute_and_synchronize_faults_surface_and_the_next_call_succeeds() {
    for operation in [
        NumericalExecutionOperation::Execute,
        NumericalExecutionOperation::Synchronize,
    ] {
        let mut b = ReferenceDeviceMemory::with_fault_plan(
            ReferenceFaultPlan::new().fail_numerical_on_call(
                NumericalPrimitive::DeviceCopy,
                operation,
                1,
            ),
        );
        let data = pattern(16, 3);
        let source = allocation(&mut b, &data);
        let mut destination = allocation(&mut b, &[0xaa; 16]);
        let mut attempt = |b: &mut ReferenceDeviceMemory| -> Result<(), BackendError> {
            b.execute_device_copy(
                ok(DeviceAllocationView::new(&source, 0, 16)),
                ok(DeviceAllocationViewMut::new(&mut destination, 0, 16)),
            )?;
            b.synchronize_device_copy()
        };
        assert!(attempt(&mut b).is_err(), "{operation:?}");
        ok(attempt(&mut b));
        assert_eq!(ok(b.read_allocation_bytes(&destination, 0, 16)), data);
    }
}

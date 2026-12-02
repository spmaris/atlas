use crate::support::*;
use atlas_backend::*;
use atlas_backend_cpu::*;

fn source_bytes(rows: usize, row_bytes: usize) -> Vec<u8> {
    (0..rows * row_bytes)
        .map(|i| {
            (i as u8)
                .wrapping_mul(31)
                .wrapping_add((i / row_bytes) as u8)
        })
        .collect()
}

fn expected(source: &[u8], row_bytes: usize, indices: &[u32]) -> Vec<u8> {
    indices
        .iter()
        .flat_map(|i| source[*i as usize * row_bytes..(*i as usize + 1) * row_bytes].to_vec())
        .collect()
}

#[test]
fn gathers_repeated_and_out_of_order_rows_bit_for_bit_at_a_row_offset() {
    for (row_bytes, rows, indices) in [
        (4_usize, 8_usize, vec![7_u32, 0, 0, 3, 7, 1]),
        (1, 3, vec![2, 1, 0]),
        (130, 5, vec![4]),
        (16, 600, (0..512_u32).map(|i| 599 - i).collect()),
        (8, 2, (0..512_u32).map(|i| i % 2).collect()),
    ] {
        let mut b = ReferenceDeviceMemory::new();
        let data = source_bytes(rows, row_bytes);
        let source = allocation(&mut b, &data);
        let count = indices.len();
        let row_offset = 3_usize;
        let total = (row_offset + count + 2) * row_bytes;
        let mut destination = allocation(&mut b, &vec![0xaa; total]);
        let g = ok(RowGatherGeometry::new(
            row_bytes as u64,
            rows as u64,
            count as u64,
        ));
        ok(b.execute_row_gather(
            ok(DeviceAllocationView::new(&source, 0, g.source_bytes())),
            &indices,
            g,
            ok(DeviceAllocationViewMut::new(
                &mut destination,
                (row_offset * row_bytes) as u64,
                g.destination_bytes(),
            )),
        ));
        ok(b.synchronize_row_gather());
        let got = ok(b.read_allocation_bytes(&destination, 0, total as u64));
        let mut want = vec![0xaa; total];
        want[row_offset * row_bytes..(row_offset + count) * row_bytes]
            .copy_from_slice(&expected(&data, row_bytes, &indices));
        assert_eq!(got, want, "{row_bytes} {rows} {count}");
        assert_eq!(
            ok(b.read_allocation_bytes(&source, 0, data.len() as u64)),
            data
        );
    }
}

#[test]
fn geometry_refuses_zero_too_many_rows_and_overflow() {
    for (row, rows, count) in [
        (0, 4, 1),
        (4, 0, 1),
        (4, 4, 0),
        (4, 4, 513),
        (u64::MAX, 2, 1),
        (1 << 62, 4, 1),
        (1 << 56, 1, 512),
    ] {
        assert!(
            RowGatherGeometry::new(row, rows, count).is_err(),
            "{row} {rows} {count}"
        );
    }
    assert!(matches!(
        RowGatherGeometry::new(4, 4, 513),
        Err(BackendError::NumericalGeometry {
            reason: NumericalGeometryFailure::RowLimit,
            ..
        })
    ));
    let g = ok(RowGatherGeometry::new(4, 4, 512));
    assert_eq!((g.source_bytes(), g.destination_bytes()), (16, 2048));
}

#[test]
fn every_refusal_leaves_the_destination_untouched() {
    let (row_bytes, rows) = (4_usize, 5_usize);
    let g = ok(RowGatherGeometry::new(row_bytes as u64, rows as u64, 3));
    let data = source_bytes(rows, row_bytes);
    #[allow(clippy::type_complexity, reason = "a local table of refusal cases")]
    let cases: Vec<(&str, Vec<u32>, u64, u64, u64, u64)> = vec![
        (
            "index equals the row count",
            vec![0, 5, 1],
            0,
            g.source_bytes(),
            0,
            g.destination_bytes(),
        ),
        (
            "index far out of range",
            vec![0, 1, u32::MAX],
            0,
            g.source_bytes(),
            0,
            g.destination_bytes(),
        ),
        (
            "last index bad",
            vec![0, 1, 99],
            0,
            g.source_bytes(),
            0,
            g.destination_bytes(),
        ),
        (
            "too few indices",
            vec![0, 1],
            0,
            g.source_bytes(),
            0,
            g.destination_bytes(),
        ),
        (
            "too many indices",
            vec![0, 1, 2, 3],
            0,
            g.source_bytes(),
            0,
            g.destination_bytes(),
        ),
        (
            "no indices",
            vec![],
            0,
            g.source_bytes(),
            0,
            g.destination_bytes(),
        ),
        (
            "short source",
            vec![0, 1, 2],
            0,
            g.source_bytes() - 4,
            0,
            g.destination_bytes(),
        ),
        (
            "long source",
            vec![0, 1, 2],
            0,
            g.source_bytes() + 4,
            0,
            g.destination_bytes(),
        ),
        (
            "short destination",
            vec![0, 1, 2],
            0,
            g.source_bytes(),
            0,
            g.destination_bytes() - 4,
        ),
        (
            "long destination",
            vec![0, 1, 2],
            0,
            g.source_bytes(),
            0,
            g.destination_bytes() + 4,
        ),
    ];
    let mut count = 0;
    for (name, indices, source_offset, source_length, destination_offset, destination_length) in
        cases
    {
        let mut b = ReferenceDeviceMemory::new();
        let mut padded = data.clone();
        padded.extend_from_slice(&[0x55; 16]);
        let source = allocation(&mut b, &padded);
        let mut destination = allocation(&mut b, &[0xaa; 64]);
        let result = b.execute_row_gather(
            ok(DeviceAllocationView::new(
                &source,
                source_offset,
                source_length,
            )),
            &indices,
            g,
            ok(DeviceAllocationViewMut::new(
                &mut destination,
                destination_offset,
                destination_length,
            )),
        );
        assert!(result.is_err(), "{name}");
        assert_eq!(
            ok(b.read_allocation_bytes(&destination, 0, 64)),
            vec![0xaa; 64],
            "{name}"
        );
        count += 1;
    }
    assert_eq!(count, 10);
    let mut b = ReferenceDeviceMemory::new();
    let source = allocation(&mut b, &data);
    let mut destination = allocation(&mut b, &[0xaa; 12]);
    let result = b.execute_row_gather(
        ok(DeviceAllocationView::new(&source, 0, g.source_bytes())),
        &[1, 7, 2],
        g,
        ok(DeviceAllocationViewMut::new(&mut destination, 0, 12)),
    );
    assert!(matches!(
        result,
        Err(BackendError::RowGatherIndexOutOfRange {
            position: 1,
            index: 7,
            rows: 5
        })
    ));
    let result = b.execute_row_gather(
        ok(DeviceAllocationView::new(&source, 0, g.source_bytes())),
        &[1, 2],
        g,
        ok(DeviceAllocationViewMut::new(&mut destination, 0, 12)),
    );
    assert!(matches!(
        result,
        Err(BackendError::RowGatherIndexCount {
            expected: 3,
            actual: 2
        })
    ));
}

#[test]
fn foreign_device_operands_are_refused_before_writing() {
    let g = ok(RowGatherGeometry::new(4, 2, 1));
    for foreign in 0..2 {
        let mut b = ReferenceDeviceMemory::new();
        let mut other = ReferenceDeviceMemory::with_reported_capacity_on_ordinal(1, 256);
        let source = if foreign == 0 {
            allocation(&mut other, &[1; 8])
        } else {
            allocation(&mut b, &[1; 8])
        };
        let mut destination = if foreign == 1 {
            allocation(&mut other, &[0xaa; 4])
        } else {
            allocation(&mut b, &[0xaa; 4])
        };
        let result = b.execute_row_gather(
            ok(DeviceAllocationView::new(&source, 0, 8)),
            &[1],
            g,
            ok(DeviceAllocationViewMut::new(&mut destination, 0, 4)),
        );
        assert!(
            matches!(result, Err(BackendError::AllocationDeviceMismatch { .. })),
            "operand {foreign}"
        );
        let read = if foreign == 1 {
            other.read_allocation_bytes(&destination, 0, 4)
        } else {
            b.read_allocation_bytes(&destination, 0, 4)
        };
        assert_eq!(ok(read), vec![0xaa; 4]);
    }
}

#[test]
fn injected_execute_and_synchronize_faults_surface_and_the_next_call_succeeds() {
    for operation in [
        NumericalExecutionOperation::Execute,
        NumericalExecutionOperation::Synchronize,
    ] {
        let mut b = ReferenceDeviceMemory::with_fault_plan(
            ReferenceFaultPlan::new().fail_numerical_on_call(
                NumericalPrimitive::RowGather,
                operation,
                1,
            ),
        );
        let g = ok(RowGatherGeometry::new(4, 2, 2));
        let source = allocation(&mut b, &[1, 2, 3, 4, 5, 6, 7, 8]);
        let mut destination = allocation(&mut b, &[0; 8]);
        let mut call = |b: &mut ReferenceDeviceMemory| -> Result<(), BackendError> {
            b.execute_row_gather(
                ok(DeviceAllocationView::new(&source, 0, 8)),
                &[1, 0],
                g,
                ok(DeviceAllocationViewMut::new(&mut destination, 0, 8)),
            )?;
            b.synchronize_row_gather()
        };
        assert!(call(&mut b).is_err(), "{operation:?}");
        ok(call(&mut b));
        assert_eq!(
            ok(b.read_allocation_bytes(&destination, 0, 8)),
            vec![5, 6, 7, 8, 1, 2, 3, 4]
        );
    }
}

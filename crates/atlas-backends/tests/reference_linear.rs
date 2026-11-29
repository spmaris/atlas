use atlas_backends::{
    DeviceAllocationView, DeviceAllocationViewMut, DeviceMemoryBackend, LinearExecutionBackend,
    ReferenceDeviceMemory,
};
use atlas_core::StoredDType;

fn ok<T, E: std::fmt::Debug>(result: Result<T, E>) -> T {
    match result {
        Ok(value) => value,
        Err(error) => panic!("{error:?}"),
    }
}
fn bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}
fn allocation(
    backend: &mut ReferenceDeviceMemory,
    bytes: &[u8],
) -> atlas_backends::ReferenceAllocation {
    let mut value = ok(backend.allocate_device_bytes(bytes.len() as u64));
    ok(backend.populate_device_allocation_from_host(&mut value, 0, bytes));
    value
}

#[test]
fn non_square_f32_and_bf16_rows_accumulate_to_exact_f32_bytes() {
    for dtype in [StoredDType::F32, StoredDType::Bf16] {
        let mut backend = ReferenceDeviceMemory::with_reported_capacity(128);
        let input = allocation(&mut backend, &bytes(&[2., -1., 0.5]));
        let values = [1_f32, 2., 4., -2., 3., 8.];
        let weight_bytes = if dtype == StoredDType::F32 {
            bytes(&values)
        } else {
            values
                .iter()
                .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
                .collect()
        };
        let weights = allocation(&mut backend, &weight_bytes);
        let mut output = allocation(&mut backend, &[0xaa; 8]);
        ok(backend.execute_linear_to_f32(
            ok(DeviceAllocationView::new(&input, 0, 12)),
            ok(DeviceAllocationView::new(
                &weights,
                0,
                weight_bytes.len() as u64,
            )),
            3,
            2,
            dtype,
            ok(DeviceAllocationViewMut::new(&mut output, 0, 8)),
        ));
        ok(backend.synchronize_linear_execution());
        assert_eq!(
            ok(backend.read_allocation_bytes(&output, 0, 8)),
            bytes(&[2., -3.])
        );
        assert_eq!(
            ok(backend.read_allocation_bytes(&input, 0, 12)),
            bytes(&[2., -1., 0.5])
        );
        assert_eq!(
            ok(backend.read_allocation_bytes(&weights, 0, weight_bytes.len() as u64)),
            weight_bytes
        );
    }
}

#[test]
fn invalid_geometry_preserves_output_and_never_executes() {
    let mut backend = ReferenceDeviceMemory::new();
    let input = allocation(&mut backend, &[0; 16]);
    let weights = allocation(&mut backend, &[0; 28]);
    let mut output = allocation(&mut backend, &[0xaa; 12]);
    for (n, m, dtype, io, il, wo, wl, oo, ol) in [
        (0, 2, StoredDType::F32, 0, 12, 0, 24, 0, 8),
        (3, 0, StoredDType::F32, 0, 12, 0, 24, 0, 8),
        (u64::MAX, 2, StoredDType::F32, 0, 12, 0, 24, 0, 8),
        (3, 2, StoredDType::U8, 0, 12, 0, 24, 0, 8),
        (3, 2, StoredDType::F32, 0, 8, 0, 24, 0, 8),
        (3, 2, StoredDType::F32, 0, 12, 0, 20, 0, 8),
        (3, 2, StoredDType::F32, 0, 12, 0, 24, 0, 4),
        (3, 2, StoredDType::F32, 1, 12, 0, 24, 0, 8),
        (3, 2, StoredDType::F32, 0, 12, 1, 24, 0, 8),
        (3, 2, StoredDType::F32, 0, 12, 0, 24, 1, 8),
    ] {
        let before = ok(backend.probe().timeline()).len();
        assert!(
            backend
                .execute_linear_to_f32(
                    ok(DeviceAllocationView::new(&input, io, il)),
                    ok(DeviceAllocationView::new(&weights, wo, wl)),
                    n,
                    m,
                    dtype,
                    ok(DeviceAllocationViewMut::new(&mut output, oo, ol))
                )
                .is_err()
        );
        assert_eq!(ok(backend.probe().timeline()).len(), before);
        assert_eq!(
            ok(backend.read_allocation_bytes(&output, 0, 12)),
            vec![0xaa; 12]
        );
    }
}

#[test]
fn linear_execution_and_synchronization_faults_are_distinct() {
    use atlas_backends::{BackendError, LinearExecutionOperation, ReferenceFaultPlan};
    for sync in [false, true] {
        let faults = if sync {
            ReferenceFaultPlan::new().fail_synchronize_linear_on_call(1)
        } else {
            ReferenceFaultPlan::new().fail_execute_linear_on_call(1)
        };
        let mut backend = ReferenceDeviceMemory::with_reported_capacity_and_fault_plan(64, faults);
        let input = allocation(&mut backend, &bytes(&[2.]));
        let weights = allocation(&mut backend, &bytes(&[3.]));
        let mut output = allocation(&mut backend, &[0xaa; 4]);
        let result = backend.execute_linear_to_f32(
            ok(DeviceAllocationView::new(&input, 0, 4)),
            ok(DeviceAllocationView::new(&weights, 0, 4)),
            1,
            1,
            StoredDType::F32,
            ok(DeviceAllocationViewMut::new(&mut output, 0, 4)),
        );
        if sync {
            ok(result);
            assert!(matches!(
                backend.synchronize_linear_execution(),
                Err(BackendError::ReferenceLinearFault {
                    operation: LinearExecutionOperation::Synchronize,
                    call: 1
                })
            ));
        } else {
            assert!(matches!(
                result,
                Err(BackendError::ReferenceLinearFault {
                    operation: LinearExecutionOperation::Execute,
                    call: 1
                })
            ));
            assert_eq!(ok(backend.read_allocation_bytes(&output, 0, 4)), [0xaa; 4]);
        }
    }
}

#[test]
fn every_linear_operand_rejects_a_foreign_device_before_writing() {
    for operand in 0..3 {
        let mut backend = ReferenceDeviceMemory::new();
        let mut foreign = ReferenceDeviceMemory::with_reported_capacity_on_ordinal(1, 64);
        let input = allocation(
            if operand == 0 {
                &mut foreign
            } else {
                &mut backend
            },
            &bytes(&[2.]),
        );
        let weights = allocation(
            if operand == 1 {
                &mut foreign
            } else {
                &mut backend
            },
            &bytes(&[3.]),
        );
        let mut output = allocation(
            if operand == 2 {
                &mut foreign
            } else {
                &mut backend
            },
            &[0xaa; 4],
        );
        assert!(matches!(
            backend.execute_linear_to_f32(
                ok(DeviceAllocationView::new(&input, 0, 4)),
                ok(DeviceAllocationView::new(&weights, 0, 4)),
                1,
                1,
                StoredDType::F32,
                ok(DeviceAllocationViewMut::new(&mut output, 0, 4))
            ),
            Err(atlas_backends::BackendError::AllocationDeviceMismatch { .. })
        ));
        let reader = if operand == 2 { &foreign } else { &backend };
        assert_eq!(ok(reader.read_allocation_bytes(&output, 0, 4)), [0xaa; 4]);
    }
}

#[test]
fn aligned_nonzero_spans_respect_row_major_boundaries_and_output_guards() {
    let mut backend = ReferenceDeviceMemory::new();
    let input = allocation(&mut backend, &bytes(&[99., 2., -1., 0.5, 99.]));
    let weights = allocation(&mut backend, &bytes(&[99., 1., 2., 4., -2., 3., 8., 99.]));
    let mut output = allocation(&mut backend, &[0xaa; 16]);
    ok(backend.execute_linear_to_f32(
        ok(DeviceAllocationView::new(&input, 4, 12)),
        ok(DeviceAllocationView::new(&weights, 4, 24)),
        3,
        2,
        StoredDType::F32,
        ok(DeviceAllocationViewMut::new(&mut output, 4, 8)),
    ));
    let mut expected = vec![0xaa; 4];
    expected.extend(bytes(&[2., -3.]));
    expected.extend([0xaa; 4]);
    assert_eq!(ok(backend.read_allocation_bytes(&output, 0, 16)), expected);
}

/// Per output row the accumulation is blocked: each 128-column block is summed
/// sequentially from zero, and the block partials are then summed in order.
/// With 130 columns the second block holds columns 128 and 129, so the exact
/// result `1 + 2^-23` (blocked) differs from the flat sequential sum, which
/// absorbs both `2^-24` terms into `1`.
#[test]
fn accumulation_is_blocked_by_128_columns_and_differs_from_a_flat_sum() {
    let columns = 130_usize;
    let tiny = 2_f32.powi(-24);
    let mut input = vec![0_f32; columns];
    input[0] = 1.;
    input[128] = 1.;
    input[129] = 1.;
    let mut row0 = vec![0_f32; columns];
    row0[0] = 1.;
    row0[128] = tiny;
    row0[129] = tiny;
    let mut row1 = vec![0_f32; columns];
    row1[0] = tiny;
    row1[1] = tiny;
    input[1] = 1.;
    row1[128] = 1.;
    let expected_row0 = f32::from_bits(0x3f80_0001);
    let expected_row1 = f32::from_bits(0x3f80_0001);
    let mut flat = 0_f32;
    for (x, w) in input.iter().zip(&row0) {
        flat += x * w;
    }
    assert_eq!(flat, 1.0);
    for dtype in [StoredDType::F32, StoredDType::Bf16] {
        let mut backend = ReferenceDeviceMemory::with_reported_capacity(8192);
        let input_bytes = bytes(&input);
        let input_allocation = allocation(&mut backend, &input_bytes);
        let values: Vec<f32> = row0.iter().chain(&row1).copied().collect();
        let weight_bytes = if dtype == StoredDType::F32 {
            bytes(&values)
        } else {
            values
                .iter()
                .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
                .collect()
        };
        let weights = allocation(&mut backend, &weight_bytes);
        let mut output = allocation(&mut backend, &[0xaa; 8]);
        ok(backend.execute_linear_to_f32(
            ok(DeviceAllocationView::new(
                &input_allocation,
                0,
                input_bytes.len() as u64,
            )),
            ok(DeviceAllocationView::new(
                &weights,
                0,
                weight_bytes.len() as u64,
            )),
            columns as u64,
            2,
            dtype,
            ok(DeviceAllocationViewMut::new(&mut output, 0, 8)),
        ));
        ok(backend.synchronize_linear_execution());
        let actual = ok(backend.read_allocation_bytes(&output, 0, 8));
        assert_eq!(
            actual,
            bytes(&[expected_row0, expected_row1]),
            "{dtype:?} blocked order"
        );
    }
}

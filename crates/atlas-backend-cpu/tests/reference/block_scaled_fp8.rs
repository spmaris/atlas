use atlas_testkit::backend::block_scaled_fp8 as support;

use atlas_backend::*;
use atlas_backend_cpu::*;
use support::*;

fn run(fixture: &Fixture) -> Vec<f32> {
    evaluate(&mut ReferenceDeviceMemory::new(), fixture)
}

/// Test-side restatement of the documented order in f32: per output row, a
/// 128-wide ascending partial sum per k-block, then `acc += partial * scale`.
fn ordered_f32(fixture: &Fixture) -> Vec<f32> {
    let (cols, rows) = (fixture.in_features as usize, fixture.out_features as usize);
    let k_blocks = cols.div_ceil(128);
    (0..rows)
        .map(|row| {
            let mut acc = 0f32;
            for kb in 0..k_blocks {
                let mut partial = 0f32;
                for k in kb * 128..((kb + 1) * 128).min(cols) {
                    partial += fixture.x[k] * e4m3_f64(fixture.codes[row * cols + k]) as f32;
                }
                acc += partial * ue8m0_f64(fixture.scales[(row / 128) * k_blocks + kb]) as f32;
            }
            acc
        })
        .collect()
}

fn assert_same_bits(actual: &[f32], expected: &[f32], name: &str) {
    assert_eq!(actual.len(), expected.len(), "{name}");
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        if e.is_nan() {
            assert!(a.is_nan(), "{name}[{i}]: {a} is not NaN");
        } else {
            assert_eq!(a.to_bits(), e.to_bits(), "{name}[{i}]: {a} vs {e}");
        }
    }
}

#[test]
fn geometry_derives_checked_scale_grid_and_byte_lengths() {
    let g = ok(BlockScaledFp8Geometry::new(200, 130));
    assert_eq!(g.in_features(), 200);
    assert_eq!(g.out_features(), 130);
    assert_eq!(g.scale_rows(), 2);
    assert_eq!(g.scale_columns(), 2);
    assert_eq!(g.input_bytes(), 800);
    assert_eq!(g.weight_bytes(), 26_000);
    assert_eq!(g.scale_bytes(), 4);
    assert_eq!(g.output_bytes(), 520);
    let g = ok(BlockScaledFp8Geometry::new(128, 128));
    assert_eq!((g.scale_rows(), g.scale_columns()), (1, 1));
    let g = ok(BlockScaledFp8Geometry::new(129, 1));
    assert_eq!((g.scale_rows(), g.scale_columns()), (1, 2));
}

#[test]
fn geometry_rejects_zero_and_overflowing_dimensions() {
    for (i, o) in [(0, 1), (1, 0), (0, 0)] {
        assert!(matches!(
            BlockScaledFp8Geometry::new(i, o),
            Err(BackendError::NumericalGeometry {
                primitive: NumericalPrimitive::BlockScaledFp8Linear,
                reason: NumericalGeometryFailure::ZeroDimension
            })
        ));
    }
    for (i, o) in [
        (u64::MAX, 1),
        (1 << 62, 1),
        (1, 1 << 62),
        (1 << 33, 1 << 33),
        (u64::MAX, u64::MAX),
    ] {
        assert!(
            matches!(
                BlockScaledFp8Geometry::new(i, o),
                Err(BackendError::NumericalGeometry {
                    primitive: NumericalPrimitive::BlockScaledFp8Linear,
                    reason: NumericalGeometryFailure::Overflow
                })
            ),
            "{i} x {o}"
        );
    }
}

#[test]
fn every_e4m3_code_decodes_through_the_linear_and_selects_its_row_block_scale() {
    let fixture = all_codes();
    let actual = run(&fixture);
    assert_eq!(actual.len(), 256);
    for (code, value) in actual.iter().enumerate() {
        let scale = if code < 128 { 1.0 } else { 4.0 };
        let expected = e4m3_f64(code as u8) * scale;
        if expected.is_nan() {
            assert!(value.is_nan(), "code {code:#04x}");
        } else if expected == 0.0 {
            // 0.0 + (+-0 * 1) accumulates into +0.0 for both signs.
            assert_eq!(value.to_bits(), 0, "code {code:#04x}");
        } else {
            assert_eq!(value.to_bits(), (expected as f32).to_bits(), "{code:#04x}");
        }
    }
    assert_eq!(actual[0x38], 1.0);
    assert_eq!(actual[0x7e], 448.0);
    assert_eq!(actual[0xfe], -448.0 * 4.0);
    assert_eq!(actual[0x01], 2f32.powi(-9));
    assert_eq!(actual[0x08], 2f32.powi(-6));
    assert_eq!(actual[0x07], 0.875 * 2f32.powi(-6));
    assert!(actual[0x7f].is_nan() && actual[0xff].is_nan());
    assert_eq!(actual.iter().filter(|v| v.is_nan()).count(), 2);
}

#[test]
fn signed_zero_codes_produce_positive_zero() {
    for code in [0x00, 0x80] {
        let out = run(&single(code, 1.0, 127));
        assert_eq!(out[0].to_bits(), 0, "code {code:#04x}");
    }
}

#[test]
fn scale_endpoints_decode_like_packed_f4_scales() {
    let out = run(&single(0x38, 1.0, 0));
    assert_eq!(out[0].to_bits(), 0x0040_0000, "byte 0 is 2^-127");
    assert_eq!(run(&single(0x38, 1.0, 1))[0], 2f32.powi(-126));
    assert_eq!(run(&single(0x38, 1.0, 254))[0], 2f32.powi(127));
    assert!(run(&single(0x38, 1.0, 255))[0].is_nan());
    // 448 * 2^127 overflows f32 to +inf; it is not clamped or turned into NaN.
    assert_eq!(run(&single(0x7e, 1.0, 254))[0], f32::INFINITY);
    assert_eq!(run(&single(0xfe, 1.0, 254))[0], f32::NEG_INFINITY);
    for fixture in scale_endpoints() {
        let expected = ordered_f32(&fixture);
        assert_same_bits(&run(&fixture), &expected, &fixture.name);
    }
}

#[test]
fn nan_codes_and_nan_scales_poison_only_their_rows() {
    let out = run(&nan_rows());
    assert_eq!(out.len(), 129);
    assert_eq!(out[0], 1.0);
    assert!(out[1].is_nan(), "0x7f on a live input");
    assert!(out[2].is_nan(), "0xff on a zero input still yields NaN");
    for (row, value) in out.iter().enumerate().take(128).skip(3) {
        assert_eq!(*value, 1.0, "row {row}");
    }
    assert!(out[128].is_nan(), "scale 255 on the second row block");
}

#[test]
fn partial_row_and_column_blocks_use_the_right_scale_entries() {
    for (out, inp) in [(130, 200), (257, 129), (1, 1), (128, 128), (129, 255)] {
        let fixture = partial_blocks(out, inp);
        let actual = run(&fixture);
        let k_blocks = (inp as usize).div_ceil(128);
        for (row, value) in actual.iter().enumerate() {
            let mut expected = 0f64;
            for kb in 0..k_blocks {
                let mut partial = 0f64;
                for k in kb * 128..((kb + 1) * 128).min(inp as usize) {
                    partial +=
                        f64::from(fixture.x[k]) * e4m3_f64(fixture.codes[row * inp as usize + k]);
                }
                expected += partial * ue8m0_f64(fixture.scales[(row / 128) * k_blocks + kb]);
            }
            assert_eq!(f64::from(*value), expected, "{out}x{inp} row {row}");
        }
    }
}

#[test]
fn partial_sum_per_k_block_is_formed_before_the_scale_is_applied() {
    let fixture = block_partial_then_scale();
    let actual = run(&fixture);
    assert_eq!(actual[0], 1.0 + 2f32.powi(-17));
    // A flat sequential f32 sum over the same products rounds every 2^-24 away.
    let mut flat = 0f32;
    assert!(fixture.x.len() >= 256);
    for value in fixture.x.iter().take(256) {
        flat += value * 1.0;
    }
    assert_eq!(flat, 1.0);
    assert_ne!(actual[0].to_bits(), flat.to_bits());
    let scaled = run(&scale_applied_to_partial());
    assert_eq!(scaled[0], 1.0 + 2f32.powi(-16));
}

#[test]
fn accumulation_inside_a_block_is_ascending_in_k() {
    let out = run(&ascending_order_within_block());
    assert_eq!(out[0], 1.0);
}

#[test]
fn every_fixture_matches_the_documented_order_bit_for_bit() {
    for fixture in all_fixtures() {
        assert_same_bits(&run(&fixture), &ordered_f32(&fixture), &fixture.name);
    }
}

fn alloc(b: &mut ReferenceDeviceMemory, len: u64) -> ReferenceAllocation {
    let mut a = ok(b.allocate_device_bytes(len));
    ok(b.populate_device_allocation_from_host(&mut a, 0, &vec![0xaa; len as usize]));
    a
}

#[test]
fn every_operand_checks_device_and_exact_span_before_backend_work() {
    let lengths = [8_u64, 4, 1, 8];
    let operands = [
        NumericalOperand::Input,
        NumericalOperand::Weights,
        NumericalOperand::Scales,
        NumericalOperand::Output,
    ];
    for changed in 0..4 {
        for delta in [-1_i64, 1] {
            let mut b = ReferenceDeviceMemory::new();
            let mut buffers: Vec<_> = lengths.iter().map(|n| alloc(&mut b, n + 2)).collect();
            let before = ok(b.probe().timeline()).len();
            let n = |i: usize| {
                if i == changed {
                    (lengths[i] as i64 + delta) as u64
                } else {
                    lengths[i]
                }
            };
            let mut output = buffers.pop().unwrap();
            let result = b.execute_block_scaled_fp8_linear_to_f32(
                ok(DeviceAllocationView::new(&buffers[0], 0, n(0))),
                ok(DeviceAllocationView::new(&buffers[1], 0, n(1))),
                ok(DeviceAllocationView::new(&buffers[2], 0, n(2))),
                ok(BlockScaledFp8Geometry::new(2, 2)),
                ok(DeviceAllocationViewMut::new(&mut output, 0, n(3))),
            );
            assert!(
                matches!(
                    result,
                    Err(BackendError::NumericalSpan { operand, expected, actual })
                        if operand == operands[changed]
                            && expected == lengths[changed]
                            && actual == n(changed)
                ),
                "operand {changed} delta {delta}: {result:?}"
            );
            assert_eq!(ok(b.probe().timeline()).len(), before);
            assert_eq!(ok(b.read_allocation_bytes(&output, 0, 8)), [0xaa; 8]);
        }
    }
}

#[test]
fn foreign_device_operands_are_rejected_before_backend_work() {
    for changed in 0..4 {
        let mut b = ReferenceDeviceMemory::new();
        let mut other = ReferenceDeviceMemory::with_reported_capacity_on_ordinal(1, 128);
        let lengths = [8_u64, 4, 1, 8];
        let mut buffers: Vec<_> = (0..4)
            .map(|i| {
                if i == changed {
                    alloc(&mut other, lengths[i])
                } else {
                    alloc(&mut b, lengths[i])
                }
            })
            .collect();
        let before = ok(b.probe().timeline()).len();
        let mut output = buffers.pop().unwrap();
        let result = b.execute_block_scaled_fp8_linear_to_f32(
            ok(DeviceAllocationView::new(&buffers[0], 0, 8)),
            ok(DeviceAllocationView::new(&buffers[1], 0, 4)),
            ok(DeviceAllocationView::new(&buffers[2], 0, 1)),
            ok(BlockScaledFp8Geometry::new(2, 2)),
            ok(DeviceAllocationViewMut::new(&mut output, 0, 8)),
        );
        assert!(
            matches!(result, Err(BackendError::AllocationDeviceMismatch { .. })),
            "operand {changed}: {result:?}"
        );
        assert_eq!(ok(b.probe().timeline()).len(), before);
    }
}

#[test]
fn f32_operands_must_be_four_byte_aligned() {
    for (changed, operand) in [(0, NumericalOperand::Input), (3, NumericalOperand::Output)] {
        let mut b = ReferenceDeviceMemory::new();
        let buffers: Vec<_> = [16_u64, 4, 1, 16]
            .iter()
            .map(|n| alloc(&mut b, *n))
            .collect();
        let mut output = alloc(&mut b, 16);
        let offset = |i: usize| if i == changed { 2 } else { 0 };
        let before = ok(b.probe().timeline()).len();
        let result = b.execute_block_scaled_fp8_linear_to_f32(
            ok(DeviceAllocationView::new(&buffers[0], offset(0), 8)),
            ok(DeviceAllocationView::new(&buffers[1], 0, 4)),
            ok(DeviceAllocationView::new(&buffers[2], 0, 1)),
            ok(BlockScaledFp8Geometry::new(2, 2)),
            ok(DeviceAllocationViewMut::new(&mut output, offset(3), 8)),
        );
        assert!(
            matches!(
                result,
                Err(BackendError::NumericalAlignment { operand: o, offset: 2, alignment: 4 })
                    if o == operand
            ),
            "{result:?}"
        );
        assert_eq!(ok(b.probe().timeline()).len(), before);
    }
}

#[test]
fn nonzero_aligned_spans_inside_larger_allocations_are_used() {
    let mut b = ReferenceDeviceMemory::new();
    let mut input = alloc(&mut b, 16);
    let mut weights = alloc(&mut b, 8);
    let mut scales = alloc(&mut b, 4);
    let mut output = alloc(&mut b, 16);
    ok(b.populate_device_allocation_from_host(&mut input, 4, &bytes_of(&[2.0, 3.0])));
    ok(b.populate_device_allocation_from_host(&mut weights, 2, &[0x38, 0x40]));
    ok(b.populate_device_allocation_from_host(&mut scales, 1, &[128]));
    ok(b.execute_block_scaled_fp8_linear_to_f32(
        ok(DeviceAllocationView::new(&input, 4, 8)),
        ok(DeviceAllocationView::new(&weights, 2, 2)),
        ok(DeviceAllocationView::new(&scales, 1, 1)),
        ok(BlockScaledFp8Geometry::new(2, 1)),
        ok(DeviceAllocationViewMut::new(&mut output, 8, 4)),
    ));
    ok(b.wait());
    let data = ok(b.read_allocation_bytes(&output, 0, 16));
    assert_eq!(data[..8], [0xaa; 8], "bytes before the span are untouched");
    assert_eq!(data[12..], [0xaa; 4], "bytes after the span are untouched");
    assert_eq!(data[8..12], 16f32.to_le_bytes());
}

fn bytes_of(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[test]
fn injected_execute_and_synchronize_faults_surface_typed_errors() {
    for expected_execute in [true, false] {
        let plan = if expected_execute {
            ReferenceFaultPlan::new()
                .fail_numerical_on_call(NumericalPrimitive::BlockScaledFp8Linear, 1)
        } else {
            ReferenceFaultPlan::new().fail_wait_on_call(1)
        };
        let mut b = ReferenceDeviceMemory::with_fault_plan(plan);
        let lengths = [4_u64, 1, 1, 4];
        let mut buffers: Vec<_> = lengths.iter().map(|n| alloc(&mut b, *n)).collect();
        let mut output = buffers.pop().unwrap();
        let executed = b.execute_block_scaled_fp8_linear_to_f32(
            ok(DeviceAllocationView::new(&buffers[0], 0, 4)),
            ok(DeviceAllocationView::new(&buffers[1], 0, 1)),
            ok(DeviceAllocationView::new(&buffers[2], 0, 1)),
            ok(BlockScaledFp8Geometry::new(1, 1)),
            ok(DeviceAllocationViewMut::new(&mut output, 0, 4)),
        );
        let synchronized = b.wait();
        if expected_execute {
            assert!(
                matches!(
                    &executed,
                    Err(BackendError::ReferenceNumericalFault {
                        primitive: NumericalPrimitive::BlockScaledFp8Linear,
                        operation: NumericalExecutionOperation::Execute,
                        call: 1
                    })
                ),
                "{executed:?}"
            );
        } else {
            assert!(
                matches!(
                    &synchronized,
                    Err(BackendError::ReferenceMemoryFault {
                        operation: DeviceMemoryOperation::Synchronize,
                        call: 1
                    })
                ),
                "{synchronized:?}"
            );
        }
    }
}

use crate::support::*;
use atlas_backend::*;
use atlas_backend_cpu::*;
use atlas_core::StoredDType;

fn host_reference(
    ratio: usize,
    width: usize,
    values: &[f32],
    scores: &[f32],
    bias: &[f32],
) -> Vec<f32> {
    let mut out = Vec::with_capacity(width);
    for c in 0..width {
        let mut max = f32::NEG_INFINITY;
        for r in 0..ratio {
            max = max.max(scores[r * width + c] + bias[r * width + c]);
        }
        let mut exps = Vec::with_capacity(ratio);
        for r in 0..ratio {
            exps.push((scores[r * width + c] + bias[r * width + c] - max).exp());
        }
        let mut total = 0.0_f32;
        for e in &exps {
            total += e;
        }
        let mut pooled = 0.0_f32;
        for r in 0..ratio {
            pooled += values[r * width + c] * (exps[r] / total);
        }
        out.push(pooled);
    }
    out
}

fn data(seed: u32, count: usize) -> Vec<f32> {
    (0..count)
        .map(|i| {
            let x = (i as u32)
                .wrapping_mul(2_654_435_761)
                .wrapping_add(seed.wrapping_mul(40_503));
            ((x >> 8) % 2001) as f32 / 250.0 - 4.0
        })
        .collect()
}

/// Rounds every value to the nearest BF16-representable F32 by truncation, so
/// the F32 and BF16 encodings of the bias carry exactly the same numbers.
fn bf16_exact(v: &[f32]) -> Vec<f32> {
    v.iter()
        .map(|x| f32::from_bits(x.to_bits() & 0xffff_0000))
        .collect()
}

fn bf16_bytes(v: &[f32]) -> Vec<u8> {
    v.iter()
        .flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}

fn run(
    b: &mut ReferenceDeviceMemory,
    shape: (u64, u64),
    dtype: StoredDType,
    inputs: (&[f32], &[f32], &[f32]),
) -> Result<Vec<f32>, BackendError> {
    let g = CompressorPoolGeometry::new(shape.0, shape.1, dtype)?;
    let va = allocation(b, &bytes(inputs.0));
    let sa = allocation(b, &bytes(inputs.1));
    let ba = if dtype == StoredDType::Bf16 {
        allocation(b, &bf16_bytes(inputs.2))
    } else {
        allocation(b, &bytes(inputs.2))
    };
    let mut y = allocation(b, &vec![0xaa; g.output_bytes() as usize]);
    b.execute_compressor_pool(
        ok(DeviceAllocationView::new(&va, 0, g.value_bytes())),
        ok(DeviceAllocationView::new(&sa, 0, g.value_bytes())),
        ok(DeviceAllocationView::new(&ba, 0, g.bias_bytes())),
        g,
        ok(DeviceAllocationViewMut::new(&mut y, 0, g.output_bytes())),
    )?;
    b.synchronize_compressor_pool()?;
    let raw = ok(b.read_allocation_bytes(&y, 0, g.output_bytes()));
    Ok(raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn assert_bits(actual: &[f32], expected: &[f32], context: &str) {
    assert_eq!(actual.len(), expected.len(), "{context}");
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(
            a.to_bits(),
            e.to_bits(),
            "{context}: channel {i}: {a} vs {e}"
        );
    }
}

#[test]
fn matches_the_oracle_order_bit_for_bit() {
    let mut covered = 0;
    for (ratio, width) in [(4_usize, 8_usize), (128, 512), (3, 5), (1, 3)] {
        let n = ratio * width;
        let (v, s, a) = (data(1, n), data(2, n), data(3, n));
        let mut b = ReferenceDeviceMemory::new();
        let got = ok(run(
            &mut b,
            (ratio as u64, width as u64),
            StoredDType::F32,
            (&v, &s, &a),
        ));
        assert_bits(
            &got,
            &host_reference(ratio, width, &v, &s, &a),
            &format!("{ratio}x{width}"),
        );
        let a16 = bf16_exact(&a);
        let got = ok(run(
            &mut b,
            (ratio as u64, width as u64),
            StoredDType::Bf16,
            (&v, &s, &a16),
        ));
        assert_bits(
            &got,
            &host_reference(ratio, width, &v, &s, &a16),
            &format!("bf16 {ratio}x{width}"),
        );
        covered += 1;
    }
    assert_eq!(covered, 4);
}

#[test]
fn large_score_spread_equal_scores_and_negative_values_match() {
    let (ratio, width) = (4_usize, 8_usize);
    let n = ratio * width;
    let zeros = vec![0.0_f32; n];
    let mut spread = data(5, n);
    for c in 0..width {
        spread[2 * width + c] += 80.0;
    }
    let negative: Vec<f32> = data(6, n).iter().map(|x| -x.abs() - 0.5).collect();
    let cases = [
        ("spread", data(4, n), spread.clone(), zeros.clone()),
        ("equal scores", data(4, n), vec![1.5; n], zeros.clone()),
        ("negative values", negative.clone(), data(7, n), data(8, n)),
        ("spread in the bias", data(9, n), zeros.clone(), {
            let mut bias = zeros.clone();
            for c in 0..width {
                bias[3 * width + c] = 80.0;
            }
            bias
        }),
    ];
    for (name, v, s, a) in cases {
        let mut b = ReferenceDeviceMemory::new();
        let got = ok(run(
            &mut b,
            (ratio as u64, width as u64),
            StoredDType::F32,
            (&v, &s, &a),
        ));
        assert_bits(&got, &host_reference(ratio, width, &v, &s, &a), name);
        assert!(got.iter().all(|x| x.is_finite()), "{name}");
    }
}

#[test]
fn geometry_refuses_zero_overflow_and_unsupported_bias_dtype() {
    for (ratio, width) in [
        (0, 8),
        (4, 0),
        (0, 0),
        (u64::MAX, 2),
        (2, u64::MAX),
        (1 << 62, 1),
    ] {
        assert!(
            CompressorPoolGeometry::new(ratio, width, StoredDType::F32).is_err(),
            "{ratio} {width}"
        );
    }
    for dtype in [StoredDType::F16, StoredDType::F64, StoredDType::U8] {
        assert!(matches!(
            CompressorPoolGeometry::new(4, 8, dtype),
            Err(BackendError::CompressorBiasDType { dtype: actual }) if actual == dtype
        ));
    }
    let g = ok(CompressorPoolGeometry::new(4, 8, StoredDType::Bf16));
    assert_eq!(
        (g.ratio(), g.width(), g.bias_dtype()),
        (4, 8, StoredDType::Bf16)
    );
    assert_eq!(
        (g.value_bytes(), g.bias_bytes(), g.output_bytes()),
        (128, 64, 32)
    );
    let g = ok(CompressorPoolGeometry::new(4, 8, StoredDType::F32));
    assert_eq!(g.bias_bytes(), 128);
}

#[test]
fn every_wrong_length_or_misaligned_operand_is_refused_before_writing() {
    let mut count = 0;
    for dtype in [StoredDType::F32, StoredDType::Bf16] {
        let g = ok(CompressorPoolGeometry::new(2, 3, dtype));
        let alignment = if dtype == StoredDType::Bf16 { 2 } else { 4 };
        for operand in 0..4 {
            for fault in 0..3 {
                let mut b = ReferenceDeviceMemory::new();
                let va = allocation(&mut b, &[0; 128]);
                let sa = allocation(&mut b, &[0; 128]);
                let ba = allocation(&mut b, &[0; 128]);
                let mut y = allocation(&mut b, &[0xaa; 128]);
                let lengths = [
                    g.value_bytes(),
                    g.value_bytes(),
                    g.bias_bytes(),
                    g.output_bytes(),
                ];
                let pick = |index: u64| {
                    let length = lengths[index as usize];
                    let align = if index == 2 { alignment } else { 4 };
                    if index != operand {
                        (0, length)
                    } else if fault == 0 {
                        (0, length - align)
                    } else if fault == 1 {
                        (0, length + align)
                    } else {
                        (1, length)
                    }
                };
                let ((vo, vl), (so, sl), (bo, bl), (yo, yl)) = (pick(0), pick(1), pick(2), pick(3));
                let result = b.execute_compressor_pool(
                    ok(DeviceAllocationView::new(&va, vo, vl)),
                    ok(DeviceAllocationView::new(&sa, so, sl)),
                    ok(DeviceAllocationView::new(&ba, bo, bl)),
                    g,
                    ok(DeviceAllocationViewMut::new(&mut y, yo, yl)),
                );
                assert!(result.is_err(), "{dtype:?} operand {operand} fault {fault}");
                assert_eq!(ok(b.read_allocation_bytes(&y, 0, 128)), [0xaa; 128]);
                count += 1;
            }
        }
    }
    assert_eq!(count, 24);
}

#[test]
fn every_foreign_device_operand_is_refused_before_writing() {
    let g = ok(CompressorPoolGeometry::new(2, 2, StoredDType::F32));
    for foreign in 0..4 {
        let mut b = ReferenceDeviceMemory::new();
        let mut other = ReferenceDeviceMemory::with_reported_capacity_on_ordinal(1, 256);
        let mut buffers: Vec<ReferenceAllocation> = (0..4)
            .map(|i| {
                if i == foreign {
                    allocation(&mut other, &[0xaa; 16])
                } else {
                    allocation(&mut b, &[0xaa; 16])
                }
            })
            .collect();
        let mut y = buffers.remove(3);
        let result = b.execute_compressor_pool(
            ok(DeviceAllocationView::new(&buffers[0], 0, 16)),
            ok(DeviceAllocationView::new(&buffers[1], 0, 16)),
            ok(DeviceAllocationView::new(&buffers[2], 0, 16)),
            g,
            ok(DeviceAllocationViewMut::new(&mut y, 0, 8)),
        );
        assert!(
            matches!(result, Err(BackendError::AllocationDeviceMismatch { .. })),
            "operand {foreign}: {result:?}"
        );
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
                NumericalPrimitive::CompressorPool,
                operation,
                1,
            ),
        );
        let (v, s, a) = (data(1, 8), data(2, 8), data(3, 8));
        let failed = run(&mut b, (4, 2), StoredDType::F32, (&v, &s, &a));
        assert!(failed.is_err(), "{operation:?}");
        let next = ok(run(&mut b, (4, 2), StoredDType::F32, (&v, &s, &a)));
        assert_bits(&next, &host_reference(4, 2, &v, &s, &a), "after fault");
    }
}

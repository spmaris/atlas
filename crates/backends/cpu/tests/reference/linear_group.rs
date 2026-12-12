use crate::support::{allocation, assert_bits, bytes, data};
use atlas_backend::*;
use atlas_backend_cpu::*;
use atlas_core::{ActivationPrecision, StoredDType};
use atlas_testkit::ok;

const PRECISIONS: [ActivationPrecision; 2] = [ActivationPrecision::Bf16, ActivationPrecision::F32];

fn view(a: &ReferenceAllocation) -> DeviceAllocationView<'_, ReferenceAllocation> {
    ok(DeviceAllocationView::new(a, 0, a.byte_len()))
}

fn view_mut(a: &mut ReferenceAllocation) -> DeviceAllocationViewMut<'_, ReferenceAllocation> {
    let n = a.byte_len();
    ok(DeviceAllocationViewMut::new(a, 0, n))
}

/// Stored weights: F32, or BF16 as the upper half of each F32 pattern.
fn weight_bytes(values: &[f32], dtype: StoredDType) -> Vec<u8> {
    match dtype {
        StoredDType::F32 => bytes(values),
        _ => values
            .iter()
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect(),
    }
}

fn read(b: &mut ReferenceDeviceMemory, a: &ReferenceAllocation, count: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; count];
    ok(b.read_f32_slice(
        ok(DeviceAllocationView::new(a, 0, count as u64 * 4)),
        &mut out,
    ));
    out
}

#[test]
fn group_is_bit_equal_to_the_individual_calls() {
    let mut b = ReferenceDeviceMemory::new();
    let columns = 40_u64;
    let rows = [33_u64, 17, 1];
    let x = data(1, columns as usize);
    for dtype in [StoredDType::F32, StoredDType::Bf16] {
        for precision in PRECISIONS {
            let xa = allocation(&mut b, &bytes(&x));
            let ws: Vec<_> = rows
                .iter()
                .map(|r| {
                    let w = data(*r as u32 + 5, (r * columns) as usize);
                    allocation(&mut b, &weight_bytes(&w, dtype))
                })
                .collect();
            let mut grouped: Vec<_> = rows
                .iter()
                .map(|r| allocation(&mut b, &vec![0; (r * 4) as usize]))
                .collect();
            let mut single: Vec<_> = rows
                .iter()
                .map(|r| allocation(&mut b, &vec![0; (r * 4) as usize]))
                .collect();
            let mut segments: Vec<_> = ws
                .iter()
                .zip(&rows)
                .zip(grouped.iter_mut())
                .map(|((w, r), out)| SequentialLinearSegment {
                    weights: view(w),
                    row_scales: None,
                    output_features: *r,
                    output: view_mut(out),
                })
                .collect();
            ok(b.execute_sequential_linear_group(
                view(&xa),
                &mut segments,
                columns,
                dtype,
                precision,
            ));
            drop(segments);
            for ((w, r), out) in ws.iter().zip(&rows).zip(single.iter_mut()) {
                ok(b.execute_sequential_linear(
                    view(&xa),
                    view(w),
                    None,
                    columns,
                    *r,
                    dtype,
                    precision,
                    view_mut(out),
                ));
            }
            for ((g, s), r) in grouped.iter().zip(&single).zip(&rows) {
                let (g, s) = (read(&mut b, g, *r as usize), read(&mut b, s, *r as usize));
                assert_bits(&g, &s, &format!("group {dtype:?} {precision:?}"));
            }
        }
    }
}

#[test]
fn group_rejects_an_empty_segment_list() {
    let mut b = ReferenceDeviceMemory::new();
    let xa = allocation(&mut b, &bytes(&data(1, 8)));
    let error = b.execute_sequential_linear_group(
        view(&xa),
        &mut [],
        8,
        StoredDType::F32,
        ActivationPrecision::F32,
    );
    assert!(matches!(
        error,
        Err(BackendError::NumericalGeometry {
            reason: NumericalGeometryFailure::SegmentCount,
            ..
        })
    ));
}

#[test]
fn fused_tail_is_bit_equal_to_the_composed_sequence() {
    let mut b = ReferenceDeviceMemory::new();
    let (inter, hidden) = (24_u64, 40_u64);
    for dtype in [StoredDType::F32, StoredDType::Bf16] {
        for precision in PRECISIONS {
            let gate = allocation(&mut b, &bytes(&data(2, inter as usize)));
            let up = allocation(&mut b, &bytes(&data(3, inter as usize)));
            let w = allocation(
                &mut b,
                &weight_bytes(&data(4, (inter * hidden) as usize), dtype),
            );
            let base = allocation(&mut b, &bytes(&data(5, hidden as usize)));
            let logit = allocation(&mut b, &bytes(&[0.7]));
            let zero =
                |b: &mut ReferenceDeviceMemory, n: u64| allocation(b, &vec![0; (n * 4) as usize]);
            let (mut act, mut projected) = (zero(&mut b, inter), zero(&mut b, hidden));
            let (mut composed, mut fused) = (zero(&mut b, hidden), zero(&mut b, hidden));
            ok(b.execute_rounded_glu(view(&gate), view(&up), inter, precision, view_mut(&mut act)));
            ok(b.execute_sequential_linear(
                view(&act),
                view(&w),
                None,
                inter,
                hidden,
                dtype,
                precision,
                view_mut(&mut projected),
            ));
            ok(b.execute_rounded_gated_add(
                view(&base),
                view(&projected),
                view(&logit),
                hidden,
                precision,
                view_mut(&mut composed),
            ));
            ok(b.execute_glu_linear_gated_add(
                view(&gate),
                view(&up),
                view(&w),
                None,
                inter,
                hidden,
                dtype,
                precision,
                view(&base),
                view(&logit),
                view_mut(&mut fused),
            ));
            let (c, f) = (
                read(&mut b, &composed, hidden as usize),
                read(&mut b, &fused, hidden as usize),
            );
            assert_bits(&f, &c, &format!("tail {dtype:?} {precision:?}"));
        }
    }
}

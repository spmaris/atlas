use super::qwen4_support::*;
use atlas_backend::*;
use atlas_core::{ActivationPrecision, StoredDType};
use atlas_testkit::ok;

fn stored(values: &[f32], dtype: StoredDType) -> Vec<u8> {
    if dtype == StoredDType::F32 {
        f32_bytes(values)
    } else {
        bf16_bytes(values)
    }
}

fn group<B: Dev + SequentialLinearGroupBackend>(
    b: &mut B,
    columns: u64,
    rows: &[u64],
    dtype: StoredDType,
    precision: ActivationPrecision,
) -> Vec<Vec<f32>> {
    let x = upload(b, &f32_bytes(&lcg(3, columns as usize, 3.0)));
    let weights: Vec<_> = rows
        .iter()
        .map(|r| {
            let w = lcg(r + 7, (r * columns) as usize, 1.0);
            let bytes = stored(&w, dtype);
            (upload(b, &bytes), bytes.len() as u64)
        })
        .collect();
    let mut outs: Vec<_> = rows.iter().map(|r| zeros(b, r * 4)).collect();
    let mut segments: Vec<_> = weights
        .iter()
        .zip(rows)
        .zip(outs.iter_mut())
        .map(|(((w, len), r), out)| SequentialLinearSegment {
            weights: view(w, *len),
            row_scales: None,
            output_features: *r,
            output: view_mut(out, r * 4),
        })
        .collect();
    ok(b.execute_sequential_linear_group(
        view(&x, columns * 4),
        &mut segments,
        columns,
        dtype,
        precision,
    ));
    drop(segments);
    outs.iter()
        .zip(rows)
        .map(|(o, r)| read_f32(b, o, *r as usize))
        .collect()
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_sequential_linear_group_is_bit_identical_to_the_cpu_reference() {
    let mut gpu = open_gpu();
    let mut cpu = open_cpu();
    // GDN projections, shared-expert gate/up/logit, attention q/k/v, and an unaligned width.
    let shapes: [(u64, &[u64]); 4] = [
        (2048, &[8192, 4096, 32, 32]),
        (2048, &[512, 512, 1]),
        (2048, &[4096, 512, 512]),
        (70, &[33, 5, 1]),
    ];
    for (columns, rows) in shapes {
        for dtype in [StoredDType::Bf16, StoredDType::F32] {
            for precision in [ActivationPrecision::Bf16, ActivationPrecision::F32] {
                let g = group(&mut gpu, columns, rows, dtype, precision);
                let c = group(&mut cpu, columns, rows, dtype, precision);
                for (i, (g, c)) in g.iter().zip(&c).enumerate() {
                    let d = diff(
                        &format!("group {columns} {rows:?}[{i}] {dtype:?} {precision:?}"),
                        g,
                        c,
                    );
                    assert_eq!(d.exact, d.total);
                }
            }
        }
    }
}

fn tail<B: Dev + GluLinearGatedAddBackend>(
    b: &mut B,
    inter: u64,
    hidden: u64,
    dtype: StoredDType,
    precision: ActivationPrecision,
) -> Vec<f32> {
    let gate = upload(b, &f32_bytes(&lcg(1, inter as usize, 4.0)));
    let up = upload(b, &f32_bytes(&lcg(2, inter as usize, 4.0)));
    let w = stored(&lcg(4, (inter * hidden) as usize, 1.0), dtype);
    let wa = upload(b, &w);
    let base = upload(b, &f32_bytes(&lcg(5, hidden as usize, 2.0)));
    let logit = upload(b, &f32_bytes(&[0.75]));
    let mut out = zeros(b, hidden * 4);
    ok(b.execute_glu_linear_gated_add(
        view(&gate, inter * 4),
        view(&up, inter * 4),
        view(&wa, w.len() as u64),
        None,
        inter,
        hidden,
        dtype,
        precision,
        view(&base, hidden * 4),
        view(&logit, 4),
        view_mut(&mut out, hidden * 4),
    ));
    read_f32(b, &out, hidden as usize)
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_glu_linear_gated_add_is_bit_identical_to_the_cpu_reference() {
    let mut gpu = open_gpu();
    let mut cpu = open_cpu();
    for (inter, hidden) in [(512_u64, 2048_u64), (70, 33), (512, 1)] {
        for dtype in [StoredDType::Bf16, StoredDType::F32] {
            for precision in [ActivationPrecision::Bf16, ActivationPrecision::F32] {
                let g = tail(&mut gpu, inter, hidden, dtype, precision);
                let c = tail(&mut cpu, inter, hidden, dtype, precision);
                let d = diff(
                    &format!("tail {inter}x{hidden} {dtype:?} {precision:?}"),
                    &g,
                    &c,
                );
                assert_eq!(d.exact, d.total);
            }
        }
    }
}

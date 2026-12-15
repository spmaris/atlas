//! The grouped linear over several inputs equals one grouped call per input and the CPU reference, bit for bit.

use super::qwen4_support::*;
use atlas_backend::*;
use atlas_core::{ActivationPrecision, StoredDType, Summation};
use atlas_testkit::ok;

fn stored(values: &[f32], dtype: StoredDType) -> Vec<u8> {
    if dtype == StoredDType::F32 {
        f32_bytes(values)
    } else {
        bf16_bytes(values)
    }
}

fn outputs<B: Dev>(b: &mut B, rows: &[u64], inputs: usize) -> Vec<B::Allocation> {
    (0..inputs)
        .flat_map(|_| rows.iter().copied())
        .map(|r| zeros(b, r * 4))
        .collect()
}

/// (rows call, one group call per input), each input-major.
fn both<B: Dev + SequentialLinearGroupBackend>(
    b: &mut B,
    columns: u64,
    rows: &[u64],
    inputs: usize,
    dtype: StoredDType,
    precision: ActivationPrecision,
) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let xs: Vec<_> = (0..inputs)
        .map(|n| upload(b, &f32_bytes(&lcg(3 + n as u64, columns as usize, 3.0))))
        .collect();
    let weights: Vec<_> = rows
        .iter()
        .map(|r| {
            let bytes = stored(&lcg(r + 7, (r * columns) as usize, 1.0), dtype);
            (upload(b, &bytes), bytes.len() as u64)
        })
        .collect();
    let mut grouped = outputs(b, rows, inputs);
    let mut single = outputs(b, rows, inputs);
    for (target, together) in [(&mut grouped, true), (&mut single, false)] {
        let mut segments: Vec<_> = target
            .iter_mut()
            .enumerate()
            .map(|(k, out)| {
                let (w, len) = &weights[k % rows.len()];
                let r = rows[k % rows.len()];
                SequentialLinearSegment {
                    weights: view(w, *len),
                    row_scales: None,
                    output_features: r,
                    output: view_mut(out, r * 4),
                }
            })
            .collect();
        let views: Vec<_> = xs.iter().map(|x| view(x, columns * 4)).collect();
        if together {
            ok(b.execute_sequential_linear_group_rows(
                &views,
                &mut segments,
                columns,
                dtype,
                precision,
            ));
        } else {
            for (x, group) in views.iter().zip(segments.chunks_mut(rows.len())) {
                ok(b.execute_sequential_linear_group(
                    x.reborrow(),
                    group,
                    columns,
                    dtype,
                    precision,
                ));
            }
        }
    }
    let read = |b: &mut B, outs: &[B::Allocation]| -> Vec<Vec<f32>> {
        outs.iter()
            .enumerate()
            .map(|(k, o)| read_f32(b, o, rows[k % rows.len()] as usize))
            .collect()
    };
    (read(b, &grouped), read(b, &single))
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_linear_group_rows_equal_one_group_per_input() {
    let mut gpu = open_gpu();
    let mut cpu = open_cpu();
    let shapes: [(u64, &[u64]); 5] = [
        (2048, &[8192, 4096, 32, 32]),
        (2048, &[4096, 512, 512]),
        (520, &[37, 100]),
        (1000, &[33, 1]),
        (70, &[33, 5, 1]),
    ];
    for summation in [Summation::Sequential, Summation::Parallel] {
        gpu.set_summation(summation);
        cpu.set_summation(summation);
        for (columns, rows) in shapes {
            for inputs in [1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16] {
                for dtype in [StoredDType::Bf16, StoredDType::F32] {
                    let precision = ActivationPrecision::Bf16;
                    let (got, want) = both(&mut gpu, columns, rows, inputs, dtype, precision);
                    let (reference, _) = both(&mut cpu, columns, rows, inputs, dtype, precision);
                    for (k, ((g, w), c)) in got.iter().zip(&want).zip(&reference).enumerate() {
                        let name =
                            format!("{summation:?} {columns} {rows:?} x{inputs} {dtype:?} [{k}]");
                        let d = diff(&name, g, w);
                        assert_eq!(d.exact, d.total, "{name}");
                        let d = diff(&format!("{name} cpu"), g, c);
                        assert_eq!(d.exact, d.total, "{name} cpu");
                    }
                }
            }
        }
    }
}

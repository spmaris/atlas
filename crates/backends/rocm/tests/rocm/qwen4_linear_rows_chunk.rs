//! The grouped linear over many inputs (the chunk kernel, more than 16 inputs per call) equals one grouped call per
//! input, bit for bit, for BF16 and int8 rows.

use super::qwen4_int8::int8;
use super::qwen4_support::*;
use atlas_backend::*;
use atlas_core::{ActivationPrecision, StoredDType, Summation};
use atlas_testkit::ok;

/// One to four segments, among them a one-row one and row counts that are not multiples of 32.
const SEGMENTS: [&[u64]; 4] = [&[1], &[32, 1], &[256, 33, 1], &[100, 1, 31, 64]];
const COUNTS: [usize; 8] = [16, 17, 24, 63, 64, 65, 200, 256];

fn check(dtype: StoredDType) {
    let mut gpu = open_gpu();
    gpu.set_summation(Summation::Parallel);
    for columns in [2048_u64, 4096] {
        let xs: Vec<_> = (0..COUNTS[COUNTS.len() - 1])
            .map(|n| {
                let x = lcg(3 + n as u64, columns as usize, 3.0);
                upload(&mut gpu, &f32_bytes(&x))
            })
            .collect();
        for rows in SEGMENTS {
            let matrices: Vec<_> = rows
                .iter()
                .map(|r| {
                    if dtype == StoredDType::I8 {
                        let m = int8(r + 7, *r, columns);
                        let scales = upload(&mut gpu, &m.scales);
                        (upload(&mut gpu, &m.codes), r * columns, Some(scales))
                    } else {
                        let bytes = bf16_bytes(&lcg(r + 7, (r * columns) as usize, 1.0));
                        (upload(&mut gpu, &bytes), bytes.len() as u64, None)
                    }
                })
                .collect();
            for count in COUNTS {
                for precision in [ActivationPrecision::F32, ActivationPrecision::Bf16] {
                    let mut got = Vec::new();
                    for together in [true, false] {
                        let mut outs: Vec<_> = (0..count)
                            .flat_map(|_| rows.iter().copied())
                            .map(|r| zeros(&mut gpu, r * 4))
                            .collect();
                        let mut segments: Vec<_> = outs
                            .iter_mut()
                            .enumerate()
                            .map(|(k, out)| {
                                let (w, len, s) = &matrices[k % rows.len()];
                                let r = rows[k % rows.len()];
                                SequentialLinearSegment {
                                    weights: view(w, *len),
                                    row_scales: s.as_ref().map(|s| view(s, r * 4)),
                                    output_features: r,
                                    output: view_mut(out, r * 4),
                                }
                            })
                            .collect();
                        let views: Vec<_> =
                            xs[..count].iter().map(|x| view(x, columns * 4)).collect();
                        if together {
                            ok(gpu.execute_sequential_linear_group_rows(
                                &views,
                                &mut segments,
                                columns,
                                dtype,
                                precision,
                            ));
                        } else {
                            for (x, group) in views.iter().zip(segments.chunks_mut(rows.len())) {
                                ok(gpu.execute_sequential_linear_group(
                                    x.reborrow(),
                                    group,
                                    columns,
                                    dtype,
                                    precision,
                                ));
                            }
                        }
                        drop(segments);
                        got.push(
                            outs.iter()
                                .enumerate()
                                .map(|(k, o)| read_f32(&mut gpu, o, rows[k % rows.len()] as usize))
                                .collect::<Vec<_>>(),
                        );
                    }
                    for (k, (g, w)) in got[0].iter().zip(&got[1]).enumerate() {
                        let name = format!(
                            "chunk {columns} {rows:?} x{count} [{k}] {dtype:?} {precision:?}"
                        );
                        let d = diff(&name, g, w);
                        assert_eq!(d.exact, d.total, "{name}");
                    }
                }
            }
        }
    }
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_linear_group_rows_of_many_bf16_inputs_equal_one_group_per_input() {
    check(StoredDType::Bf16);
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_int8_linear_group_rows_of_many_inputs_equal_one_group_per_input() {
    check(StoredDType::I8);
}

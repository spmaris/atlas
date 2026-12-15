//! Int8 dense matrices on the multi-input HIP kernels, the hyper-connection mix and the n-gram projections against
//! the CPU reference under both summation settings.
use super::qwen4_int8::{PRECISIONS, SUMMATIONS, devices, exact, int8};
use super::qwen4_support::*;
use atlas_backend::*;
use atlas_core::{ActivationPrecision, StoredDType};
use atlas_testkit::ok;

const INPUTS: [usize; 11] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16];

fn inputs<B: Dev>(b: &mut B, columns: u64, count: usize) -> Vec<B::Allocation> {
    (0..count)
        .map(|n| upload(b, &f32_bytes(&lcg(3 + n as u64, columns as usize, 3.0))))
        .collect()
}

/// `inputs` with every fifth value of input `n` from offset `n` set to +0.0 and every eleventh to -0.0.
fn inputs_with_zeros<B: Dev>(b: &mut B, columns: u64, count: usize) -> Vec<B::Allocation> {
    (0..count)
        .map(|n| {
            let mut x = lcg(3 + n as u64, columns as usize, 3.0);
            for (i, v) in x.iter_mut().enumerate() {
                if (i + n) % 5 == 0 {
                    *v = 0.0;
                } else if (i + n) % 11 == 0 {
                    *v = -0.0;
                }
            }
            upload(b, &f32_bytes(&x))
        })
        .collect()
}

fn group_rows<B: Dev + SequentialLinearGroupBackend>(
    b: &mut B,
    columns: u64,
    rows: &[u64],
    count: usize,
    precision: ActivationPrecision,
) -> Vec<Vec<f32>> {
    let xs = inputs(b, columns, count);
    group_rows_of(b, xs, columns, rows, count, precision)
}

fn group_rows_of<B: Dev + SequentialLinearGroupBackend>(
    b: &mut B,
    xs: Vec<B::Allocation>,
    columns: u64,
    rows: &[u64],
    count: usize,
    precision: ActivationPrecision,
) -> Vec<Vec<f32>> {
    let matrices: Vec<_> = rows
        .iter()
        .map(|r| {
            let m = int8(r + 7, *r, columns);
            (upload(b, &m.codes), upload(b, &m.scales))
        })
        .collect();
    let mut outs: Vec<_> = (0..count)
        .flat_map(|_| rows.iter().copied())
        .map(|r| zeros(b, r * 4))
        .collect();
    let mut segments: Vec<_> = outs
        .iter_mut()
        .enumerate()
        .map(|(k, out)| {
            let (w, s) = &matrices[k % rows.len()];
            let r = rows[k % rows.len()];
            SequentialLinearSegment {
                weights: view(w, r * columns),
                row_scales: Some(view(s, r * 4)),
                output_features: r,
                output: view_mut(out, r * 4),
            }
        })
        .collect();
    let views: Vec<_> = xs.iter().map(|x| view(x, columns * 4)).collect();
    ok(b.execute_sequential_linear_group_rows(
        &views,
        &mut segments,
        columns,
        StoredDType::I8,
        precision,
    ));
    drop(segments);
    outs.iter()
        .enumerate()
        .map(|(k, o)| read_f32(b, o, rows[k % rows.len()] as usize))
        .collect()
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_int8_linear_group_rows_are_bit_identical_to_the_cpu_reference() {
    let shapes: [(u64, &[u64]); 5] = [
        (2048, &[8192, 4096, 32, 32]),
        (1040, &[37, 100]),
        (528, &[33, 1]),
        (70, &[33, 5, 1]),
        (13, &[9]),
    ];
    for summation in SUMMATIONS {
        let (mut gpu, mut cpu) = devices(summation);
        for (columns, rows) in shapes {
            for count in INPUTS {
                for precision in PRECISIONS {
                    let g = group_rows(&mut gpu, columns, rows, count, precision);
                    let c = group_rows(&mut cpu, columns, rows, count, precision);
                    for (k, (g, c)) in g.iter().zip(&c).enumerate() {
                        let name = format!(
                            "int8_rows {columns} {rows:?} x{count} [{k}] {precision:?} {summation:?}"
                        );
                        exact(&name, g, c);
                    }
                }
            }
        }
    }
}

/// Int8 rows of 2048 columns take the lane kernel from three inputs on (four- and eight-input forms, and the split
/// form past eight), and the wave or team kernels below; every input count from 1 to 16, with row counts that are
/// not multiples of the lane kernel's 32 rows per block and inputs that hold zeros of both signs.
#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_int8_lane_rows_are_bit_identical_to_the_cpu_reference() {
    let segments: [&[u64]; 3] = [
        &[1, 31, 33, 100],
        &[4096, 31],
        &[2048, 100, 1, 33, 32, 64, 31],
    ];
    for summation in SUMMATIONS {
        let (mut gpu, mut cpu) = devices(summation);
        for rows in segments {
            for count in 1..=16 {
                for precision in PRECISIONS {
                    let xg = inputs_with_zeros(&mut gpu, 2048, count);
                    let g = group_rows_of(&mut gpu, xg, 2048, rows, count, precision);
                    let xc = inputs_with_zeros(&mut cpu, 2048, count);
                    let c = group_rows_of(&mut cpu, xc, 2048, rows, count, precision);
                    for (k, (g, c)) in g.iter().zip(&c).enumerate() {
                        let name = format!(
                            "lane_rows {rows:?} x{count} [{k}] {precision:?} {summation:?}"
                        );
                        exact(&name, g, c);
                    }
                }
            }
        }
    }
}

/// Int8 rows of 4096 columns take the team kernel up to six inputs, the wave kernel at seven and eight, and the split
/// lane kernel past eight
/// (inputs 0..8 and 8..count in paired blocks); every input count from 2 to 16, with row counts that are not
/// multiples of 32.
#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_int8_split_rows_of_4096_columns_are_bit_identical_to_the_cpu_reference() {
    let segments: [&[u64]; 2] = [&[2048, 31, 33], &[1, 100, 64]];
    for summation in SUMMATIONS {
        let (mut gpu, mut cpu) = devices(summation);
        for rows in segments {
            for count in 2..=16 {
                for precision in PRECISIONS {
                    let xg = inputs_with_zeros(&mut gpu, 4096, count);
                    let g = group_rows_of(&mut gpu, xg, 4096, rows, count, precision);
                    let xc = inputs_with_zeros(&mut cpu, 4096, count);
                    let c = group_rows_of(&mut cpu, xc, 4096, rows, count, precision);
                    for (k, (g, c)) in g.iter().zip(&c).enumerate() {
                        let name = format!(
                            "split_rows 4096 {rows:?} x{count} [{k}] {precision:?} {summation:?}"
                        );
                        exact(&name, g, c);
                    }
                }
            }
        }
    }
}

fn joined<B: Dev + SequentialLinearGroupBackend>(
    b: &mut B,
    columns: u64,
    rows: u64,
    count: usize,
    precision: ActivationPrecision,
) -> Vec<f32> {
    let xs = inputs(b, columns, count);
    let m = int8(rows, rows, columns);
    let w = upload(b, &m.codes);
    let s = upload(b, &m.scales);
    let total = rows * count as u64;
    let mut out = zeros(b, total * 4);
    let views: Vec<_> = xs.iter().map(|x| view(x, columns * 4)).collect();
    ok(b.execute_sequential_linear_rows_joined(
        &views,
        view(&w, rows * columns),
        Some(view(&s, rows * 4)),
        columns,
        rows,
        StoredDType::I8,
        precision,
        view_mut(&mut out, total * 4),
    ));
    read_f32(b, &out, total as usize)
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_int8_rows_joined_are_bit_identical_to_the_cpu_reference() {
    for summation in SUMMATIONS {
        let (mut gpu, mut cpu) = devices(summation);
        for (columns, rows) in [(2048_u64, 256_u64), (70, 33), (13, 3)] {
            for count in INPUTS {
                for precision in PRECISIONS {
                    let g = joined(&mut gpu, columns, rows, count, precision);
                    let c = joined(&mut cpu, columns, rows, count, precision);
                    let name = format!(
                        "int8_joined {columns}x{rows} x{count} {precision:?} {summation:?}"
                    );
                    exact(&name, &g, &c);
                }
            }
        }
    }
}

fn tail_rows<B: Dev + GluLinearGatedAddBackend>(
    b: &mut B,
    inter: u64,
    hidden: u64,
    count: usize,
    dtype: StoredDType,
    precision: ActivationPrecision,
) -> Vec<Vec<f32>> {
    let gates: Vec<_> = (0..count)
        .map(|n| upload(b, &f32_bytes(&lcg(1 + 10 * n as u64, inter as usize, 4.0))))
        .collect();
    let ups: Vec<_> = (0..count)
        .map(|n| upload(b, &f32_bytes(&lcg(2 + 10 * n as u64, inter as usize, 4.0))))
        .collect();
    let bases: Vec<_> = (0..count)
        .map(|n| upload(b, &f32_bytes(&lcg(5 + 10 * n as u64, hidden as usize, 2.0))))
        .collect();
    let logits: Vec<_> = (0..count)
        .map(|n| upload(b, &f32_bytes(&[0.25 * n as f32 - 1.0])))
        .collect();
    let (w, s) = if dtype == StoredDType::I8 {
        let m = int8(4, hidden, inter);
        (upload(b, &m.codes), Some(upload(b, &m.scales)))
    } else {
        (
            upload(b, &stored(&lcg(4, (hidden * inter) as usize, 1.0), dtype)),
            None,
        )
    };
    let mut outs: Vec<_> = (0..count).map(|_| zeros(b, hidden * 4)).collect();
    let gv: Vec<_> = gates.iter().map(|a| view(a, inter * 4)).collect();
    let uv: Vec<_> = ups.iter().map(|a| view(a, inter * 4)).collect();
    let bv: Vec<_> = bases.iter().map(|a| view(a, hidden * 4)).collect();
    let lv: Vec<_> = logits.iter().map(|a| view(a, 4)).collect();
    let mut ov: Vec<_> = outs.iter_mut().map(|a| view_mut(a, hidden * 4)).collect();
    ok(b.execute_glu_linear_gated_add_rows(
        &gv,
        &uv,
        view(&w, inter * hidden * u64::from(dtype.bits_per_element() / 8)),
        s.as_ref().map(|s| view(s, hidden * 4)),
        inter,
        hidden,
        dtype,
        precision,
        &bv,
        &lv,
        &mut ov,
    ));
    drop(ov);
    outs.iter()
        .map(|o| read_f32(b, o, hidden as usize))
        .collect()
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_int8_glu_linear_gated_add_rows_are_bit_identical_to_the_cpu_reference() {
    for summation in SUMMATIONS {
        let (mut gpu, mut cpu) = devices(summation);
        let shapes = [
            (512_u64, 2048_u64),
            (1040, 300),
            (520, 37),
            (528, 33),
            (70, 33),
            (13, 9),
        ];
        for ((inter, hidden), dtype) in shapes
            .into_iter()
            .flat_map(|s| [(s, StoredDType::I8), (s, StoredDType::Bf16)])
        {
            for count in INPUTS {
                for precision in PRECISIONS {
                    let g = tail_rows(&mut gpu, inter, hidden, count, dtype, precision);
                    let c = tail_rows(&mut cpu, inter, hidden, count, dtype, precision);
                    for (k, (g, c)) in g.iter().zip(&c).enumerate() {
                        let name = format!(
                            "tail_rows {inter}x{hidden} {dtype:?} x{count} [{k}] {precision:?} {summation:?}"
                        );
                        exact(&name, g, c);
                    }
                }
            }
        }
    }
}

/// Int8 shared-expert down projections of 512 columns take the lane gated-add kernel from two to eight inputs;
/// every input count from 1 to 9, with output row counts that are not multiples of 32.
#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_int8_lane_gated_add_rows_are_bit_identical_to_the_cpu_reference() {
    for summation in SUMMATIONS {
        let (mut gpu, mut cpu) = devices(summation);
        for hidden in [2048_u64, 300, 37, 33, 1] {
            for count in 1..=9 {
                for precision in PRECISIONS {
                    let g = tail_rows(&mut gpu, 512, hidden, count, StoredDType::I8, precision);
                    let c = tail_rows(&mut cpu, 512, hidden, count, StoredDType::I8, precision);
                    for (k, (g, c)) in g.iter().zip(&c).enumerate() {
                        let name = format!(
                            "lane_gated_add 512x{hidden} x{count} [{k}] {precision:?} {summation:?}"
                        );
                        exact(&name, g, c);
                    }
                }
            }
        }
    }
}

fn stored(values: &[f32], dtype: StoredDType) -> Vec<u8> {
    if dtype == StoredDType::F32 {
        f32_bytes(values)
    } else {
        bf16_bytes(values)
    }
}

/// The mix of `count` bundles with int8 down and up; returns each bundle's mixed row and inject coefficients.
fn mix<B: Dev + LowRankHyperConnectionExecutionBackend>(
    b: &mut B,
    (streams, hidden, rank): (u64, u64, u64),
    count: usize,
    dtype: StoredDType,
    precision: ActivationPrecision,
) -> Vec<Vec<f32>> {
    let width = streams * hidden;
    let element = if dtype == StoredDType::F32 { 4 } else { 2 };
    let g = ok(LowRankHyperGeometry::new(
        streams, hidden, rank, 1e-6, precision, dtype,
    ));
    let xs: Vec<_> = (0..count)
        .map(|n| upload(b, &f32_bytes(&lcg(1 + n as u64, width as usize, 4.0))))
        .collect();
    let norm = upload(b, &stored(&lcg(2, width as usize, 0.5), dtype));
    let down = int8(3, rank, width);
    let up = int8(4, width, rank);
    let (dc, ds) = (upload(b, &down.codes), upload(b, &down.scales));
    let (uc, us) = (upload(b, &up.codes), upload(b, &up.scales));
    let inj = upload(b, &stored(&lcg(5, (streams * width) as usize, 0.05), dtype));
    let weights = LowRankHyperWeights {
        norm: view(&norm, width * element),
        down: view(&dc, rank * width),
        down_scale: Some(view(&ds, rank * 4)),
        up: view(&uc, width * rank),
        up_scale: Some(view(&us, width * 4)),
    };
    let mut mixed: Vec<_> = (0..count).map(|_| zeros(b, hidden * 4)).collect();
    let mut coefficients: Vec<_> = (0..count).map(|_| zeros(b, streams * 4)).collect();
    let xv: Vec<_> = xs.iter().map(|x| view(x, width * 4)).collect();
    let mut mv: Vec<_> = mixed.iter_mut().map(|m| view_mut(m, hidden * 4)).collect();
    let mut cv: Vec<_> = coefficients
        .iter_mut()
        .map(|c| view_mut(c, streams * 4))
        .collect();
    if count == 1 {
        ok(b.execute_low_rank_hyper_mix(
            xv[0].reborrow(),
            weights,
            Some(HyperInject {
                weights: view(&inj, streams * width * element),
                output: cv.remove(0),
            }),
            g,
            mv.remove(0),
        ));
    } else {
        ok(b.execute_low_rank_hyper_mix_rows(
            &xv,
            &weights,
            Some(view(&inj, streams * width * element)),
            &mut cv,
            g,
            &mut mv,
        ));
    }
    drop((mv, cv));
    let mut out = Vec::new();
    for n in 0..count {
        out.push(read_f32(b, &mixed[n], hidden as usize));
        out.push(read_f32(b, &coefficients[n], streams as usize));
    }
    out
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_int8_low_rank_hyper_mix_matches_the_cpu_reference() {
    for summation in SUMMATIONS {
        let (mut gpu, mut cpu) = devices(summation);
        for shape in [(4_u64, 2048_u64, 256_u64), (3, 1000, 70), (2, 37, 9)] {
            for count in [1, 2, 3, 5, 8, 9, 16] {
                for dtype in [StoredDType::F32, StoredDType::Bf16] {
                    for precision in PRECISIONS {
                        let g = mix(&mut gpu, shape, count, dtype, precision);
                        let c = mix(&mut cpu, shape, count, dtype, precision);
                        for (k, (g, c)) in g.iter().zip(&c).enumerate() {
                            let name = format!(
                                "int8_mix {shape:?} x{count} [{k}] {dtype:?} {precision:?} {summation:?}"
                            );
                            let d = diff(&name, g, c);
                            // The exponential inside sigmoid and silu is the only place the backends may differ.
                            assert!(d.max_abs <= 1e-5 * 5.0, "{name}");
                        }
                    }
                }
            }
        }
    }
}

/// Four consecutive tokens through the n-gram embedding with int8 key and value projections.
fn ngram<B: Dev + NgramEmbeddingExecutionBackend>(
    b: &mut B,
    (s, h, e): (u64, u64, u64),
    dtype: StoredDType,
    precision: ActivationPrecision,
) -> Vec<Vec<f32>> {
    let (k, d) = (4_u64, 2_u64);
    let width = s * h;
    let element = if dtype == StoredDType::F32 { 4 } else { 2 };
    let g = ok(NgramEmbeddingGeometry::new(
        s, h, e, k, d, 1e-6, precision, dtype,
    ));
    let key = int8(1, width, e);
    let value = int8(2, h, e);
    let (kc, ks) = (upload(b, &key.codes), upload(b, &key.scales));
    let (vc, vs) = (upload(b, &value.codes), upload(b, &value.scales));
    let nk = upload(b, &stored(&lcg(3, width as usize, 0.5), dtype));
    let nq = upload(b, &stored(&lcg(4, width as usize, 0.5), dtype));
    let nc = upload(b, &stored(&lcg(5, width as usize, 0.5), dtype));
    let conv = upload(b, &stored(&lcg(6, (width * k) as usize, 0.7), dtype));
    let history_bytes = (k - 1) * d * width * 4;
    let mut history = zeros(b, history_bytes);
    let mut outputs = Vec::new();
    for token in 0..4_u64 {
        let streams = upload(b, &f32_bytes(&lcg(10 + token, width as usize, 2.0)));
        let rows = upload(b, &f32_bytes(&lcg(20 + token, e as usize, 1.0)));
        let mut out = zeros(b, width * 4);
        ok(b.execute_ngram_embedding(
            view(&streams, width * 4),
            view(&rows, e * 4),
            NgramEmbeddingWeights {
                key: view(&kc, width * e),
                key_scale: Some(view(&ks, width * 4)),
                value: view(&vc, h * e),
                value_scale: Some(view(&vs, h * 4)),
                norm_key: view(&nk, width * element),
                norm_query: view(&nq, width * element),
                norm_conv: view(&nc, width * element),
                conv: view(&conv, width * k * element),
            },
            g,
            view_mut(&mut history, history_bytes),
            view_mut(&mut out, width * 4),
        ));
        outputs.push(read_f32(b, &out, width as usize));
    }
    outputs.push(read_f32(b, &history, (history_bytes / 4) as usize));
    outputs
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_int8_ngram_embedding_matches_the_cpu_reference() {
    for summation in SUMMATIONS {
        let (mut gpu, mut cpu) = devices(summation);
        for shape in [(2_u64, 9_u64, 7_u64), (4, 130, 50), (4, 2048, 2048)] {
            for dtype in [StoredDType::F32, StoredDType::Bf16] {
                for precision in PRECISIONS {
                    let g = ngram(&mut gpu, shape, dtype, precision);
                    let c = ngram(&mut cpu, shape, dtype, precision);
                    for (i, (gv, cv)) in g.iter().zip(&c).enumerate() {
                        let name = format!(
                            "int8_ngram {shape:?} {dtype:?} {precision:?} {summation:?} #{i}"
                        );
                        let d = diff(&name, gv, cv);
                        assert!(d.max_abs <= 1e-3, "{name}");
                    }
                }
            }
        }
    }
}

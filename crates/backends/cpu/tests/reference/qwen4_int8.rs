//! I8 codes with per-row F32 scales on the CPU reference device against an
//! independent model of `round(scale * parallel_sum(code * x))` with fused multiply-adds.
use crate::support::{allocation, assert_bits, bytes, data, floats};
use atlas_backend::*;
use atlas_backend_cpu::*;
use atlas_core::{ActivationPrecision, SUMMATION_GROUP, SUMMATION_LANES, StoredDType, Summation};
use atlas_oracle::qwen4::math::Precision;
use atlas_testkit::ok;

const BF16_MODE: (Precision, ActivationPrecision) = (Precision::Bf16, ActivationPrecision::Bf16);
const MODES: [(Precision, ActivationPrecision); 2] =
    [BF16_MODE, (Precision::F32, ActivationPrecision::F32)];

fn device(order: Summation) -> ReferenceDeviceMemory {
    let mut b = ReferenceDeviceMemory::new();
    b.set_summation(order);
    b
}

fn v(a: &ReferenceAllocation) -> DeviceAllocationView<'_, ReferenceAllocation> {
    ok(DeviceAllocationView::new(a, 0, a.byte_len()))
}

fn vm(a: &mut ReferenceAllocation) -> DeviceAllocationViewMut<'_, ReferenceAllocation> {
    let n = a.byte_len();
    ok(DeviceAllocationViewMut::new(a, 0, n))
}

fn span(
    a: &ReferenceAllocation,
    offset: u64,
    len: u64,
) -> DeviceAllocationView<'_, ReferenceAllocation> {
    ok(DeviceAllocationView::new(a, offset, len))
}

fn read(b: &mut ReferenceDeviceMemory, a: &ReferenceAllocation, n: usize) -> Vec<f32> {
    ok(b.wait());
    floats(&ok(b.read_allocation_bytes(a, 0, n as u64 * 4)))
}

fn zeros(b: &mut ReferenceDeviceMemory, n: usize) -> ReferenceAllocation {
    allocation(b, &vec![0; n * 4])
}

/// Codes over the whole `[-127, 127]` range, including both extremes.
fn codes(rows: usize, cols: usize, seed: u32) -> Vec<i8> {
    let mut out: Vec<i8> = data(seed, rows * cols)
        .iter()
        .map(|x| (x * 31.7).round().clamp(-127.0, 127.0) as i8)
        .collect();
    out[0] = 127;
    let last = out.len() - 1;
    out[last] = -127;
    out
}

fn code_bytes(c: &[i8]) -> Vec<u8> {
    c.iter().map(|c| *c as u8).collect()
}

fn scales(rows: usize, seed: u32) -> Vec<f32> {
    data(seed, rows)
        .iter()
        .map(|x| 0.002 + (x + 4.0) / 800.0)
        .collect()
}

/// Power-of-two scales: scaling then rounding equals rounding then scaling.
fn pow2_scales(rows: usize) -> Vec<f32> {
    (0..rows)
        .map(|i| 2.0_f32.powi(-6 - (i % 5) as i32))
        .collect()
}

fn dequantized(c: &[i8], s: &[f32], cols: usize) -> Vec<f32> {
    c.iter()
        .enumerate()
        .map(|(i, q)| f32::from(*q) * s[i / cols])
        .collect()
}

/// Lane `(k / SUMMATION_GROUP) % SUMMATION_LANES` takes code `k` times `x[k]` with one fused multiply-add.
fn lane_sum(codes: &[i8], x: &[f32]) -> f32 {
    let mut lanes = [0.0_f32; SUMMATION_LANES];
    for (k, code) in codes.iter().enumerate() {
        let lane = &mut lanes[(k / SUMMATION_GROUP) % SUMMATION_LANES];
        *lane = f32::from(*code).mul_add(x[k], *lane);
    }
    let mut width = SUMMATION_LANES;
    while width > 1 {
        width /= 2;
        for j in 0..width {
            lanes[j] = lanes[2 * j] + lanes[2 * j + 1];
        }
    }
    lanes[0]
}

fn model(c: &[i8], s: &[f32], x: &[f32], cols: usize, mode: Precision) -> Vec<f32> {
    s.iter()
        .enumerate()
        .map(|(n, scale)| mode.r(lane_sum(&c[n * cols..(n + 1) * cols], x) * scale))
        .collect()
}

fn linear(
    b: &mut ReferenceDeviceMemory,
    x: &[f32],
    c: &[i8],
    s: &[f32],
    cols: usize,
    p: ActivationPrecision,
) -> Vec<f32> {
    let rows = s.len();
    let (xa, wa, sa) = (
        allocation(b, &bytes(x)),
        allocation(b, &code_bytes(c)),
        allocation(b, &bytes(s)),
    );
    let mut out = zeros(b, rows);
    ok(b.execute_sequential_linear(
        v(&xa),
        v(&wa),
        Some(v(&sa)),
        cols as u64,
        rows as u64,
        StoredDType::I8,
        p,
        vm(&mut out),
    ));
    read(b, &out, rows)
}

#[test]
fn int8_linear_matches_the_formula_under_both_summation_orders() {
    let shapes = [
        (1, 1),
        (3, 7),
        (5, 8),
        (4, 9),
        (2, 33),
        (6, 513),
        (3, 1025),
        (2, 2048),
    ];
    for (mode, p) in MODES {
        for (rows, cols) in shapes {
            let c = codes(rows, cols, 3 + cols as u32);
            let s = scales(rows, 9);
            let x: Vec<f32> = data(5 + cols as u32, cols)
                .iter()
                .map(|x| mode.r(*x))
                .collect();
            let want = model(&c, &s, &x, cols, mode);
            for order in [Summation::Sequential, Summation::Parallel] {
                let got = linear(&mut device(order), &x, &c, &s, cols, p);
                assert_bits(&got, &want, &format!("{order:?} {rows}x{cols}"));
            }
        }
    }
}

#[test]
fn int8_linear_row_range_uses_the_aligned_scales() {
    let (rows, cols) = (6, 40);
    let (c, s) = (codes(rows, cols, 1), scales(rows, 2));
    let x = data(3, cols);
    let mut b = device(Summation::Sequential);
    let (xa, wa, sa) = (
        allocation(&mut b, &bytes(&x)),
        allocation(&mut b, &code_bytes(&c)),
        allocation(&mut b, &bytes(&s)),
    );
    let mut out = zeros(&mut b, 3);
    ok(b.execute_sequential_linear(
        v(&xa),
        span(&wa, 2 * cols as u64, 3 * cols as u64),
        Some(span(&sa, 8, 12)),
        cols as u64,
        3,
        StoredDType::I8,
        ActivationPrecision::F32,
        vm(&mut out),
    ));
    let want = model(&c[2 * cols..5 * cols], &s[2..5], &x, cols, Precision::F32);
    assert_bits(&read(&mut b, &out, 3), &want, "row range");
}

#[test]
fn int8_group_group_rows_and_rows_joined_equal_the_single_calls() {
    let cols = 37;
    let rows = [5_usize, 3];
    for (mode, p) in MODES {
        let inputs: Vec<Vec<f32>> = (0..2).map(|i| data(40 + i, cols)).collect();
        let cs: Vec<Vec<i8>> = rows.iter().map(|r| codes(*r, cols, *r as u32)).collect();
        let ss: Vec<Vec<f32>> = rows.iter().map(|r| scales(*r, 20 + *r as u32)).collect();
        let mut b = device(Summation::Sequential);
        let xs: Vec<_> = inputs
            .iter()
            .map(|x| allocation(&mut b, &bytes(x)))
            .collect();
        let ws: Vec<_> = cs
            .iter()
            .map(|c| allocation(&mut b, &code_bytes(c)))
            .collect();
        let sc: Vec<_> = ss.iter().map(|s| allocation(&mut b, &bytes(s))).collect();
        // group_rows: input-major segments.
        let mut outs: Vec<_> = (0..2)
            .flat_map(|_| rows.to_vec())
            .map(|r| zeros(&mut b, r))
            .collect();
        let mut segments: Vec<_> = outs
            .iter_mut()
            .enumerate()
            .map(|(i, out)| SequentialLinearSegment {
                weights: v(&ws[i % 2]),
                row_scales: Some(v(&sc[i % 2])),
                output_features: rows[i % 2] as u64,
                output: vm(out),
            })
            .collect();
        let views: Vec<_> = xs.iter().map(v).collect();
        ok(b.execute_sequential_linear_group_rows(
            &views,
            &mut segments,
            cols as u64,
            StoredDType::I8,
            p,
        ));
        drop(segments);
        for (i, out) in outs.iter().enumerate() {
            let want = model(&cs[i % 2], &ss[i % 2], &inputs[i / 2], cols, mode);
            assert_bits(
                &read(&mut b, out, rows[i % 2]),
                &want,
                &format!("group_rows {i}"),
            );
        }
        // rows_joined over the first weights.
        let total = 2 * rows[0];
        let mut joined = zeros(&mut b, total);
        ok(b.execute_sequential_linear_rows_joined(
            &views,
            v(&ws[0]),
            Some(v(&sc[0])),
            cols as u64,
            rows[0] as u64,
            StoredDType::I8,
            p,
            vm(&mut joined),
        ));
        let got = read(&mut b, &joined, total);
        for (n, x) in inputs.iter().enumerate() {
            let want = model(&cs[0], &ss[0], x, cols, mode);
            assert_bits(&got[n * rows[0]..(n + 1) * rows[0]], &want, "rows_joined");
        }
    }
}

#[test]
fn int8_glu_linear_gated_add_equals_the_composed_calls() {
    let (inter, hidden) = (300, 6);
    for (mode, p) in MODES {
        let (gate, up) = (data(1, inter), data(2, inter));
        let (base, logit) = (data(3, hidden), [0.7_f32]);
        let (c, s) = (codes(hidden, inter, 7), scales(hidden, 8));
        let mut b = device(Summation::Parallel);
        let (ga, ua, wa, sa, ba, la) = (
            allocation(&mut b, &bytes(&gate)),
            allocation(&mut b, &bytes(&up)),
            allocation(&mut b, &code_bytes(&c)),
            allocation(&mut b, &bytes(&s)),
            allocation(&mut b, &bytes(&base)),
            allocation(&mut b, &bytes(&logit)),
        );
        let (mut act, mut projected) = (zeros(&mut b, inter), zeros(&mut b, hidden));
        let (mut composed, mut fused) = (zeros(&mut b, hidden), zeros(&mut b, hidden));
        ok(b.execute_rounded_glu(v(&ga), v(&ua), inter as u64, p, vm(&mut act)));
        ok(b.execute_sequential_linear(
            v(&act),
            v(&wa),
            Some(v(&sa)),
            inter as u64,
            hidden as u64,
            StoredDType::I8,
            p,
            vm(&mut projected),
        ));
        let activation = read(&mut b, &act, inter);
        assert_bits(
            &read(&mut b, &projected, hidden),
            &model(&c, &s, &activation, inter, mode),
            "projection",
        );
        ok(b.execute_rounded_gated_add(
            v(&ba),
            v(&projected),
            v(&la),
            hidden as u64,
            p,
            vm(&mut composed),
        ));
        ok(b.execute_glu_linear_gated_add(
            v(&ga),
            v(&ua),
            v(&wa),
            Some(v(&sa)),
            inter as u64,
            hidden as u64,
            StoredDType::I8,
            p,
            v(&ba),
            v(&la),
            vm(&mut fused),
        ));
        let want = read(&mut b, &composed, hidden);
        assert_bits(&read(&mut b, &fused, hidden), &want, "fused");
        let mut rows_out = [zeros(&mut b, hidden), zeros(&mut b, hidden)];
        let [r0, r1] = &mut rows_out;
        ok(b.execute_glu_linear_gated_add_rows(
            &[v(&ga), v(&ga)],
            &[v(&ua), v(&ua)],
            v(&wa),
            Some(v(&sa)),
            inter as u64,
            hidden as u64,
            StoredDType::I8,
            p,
            &[v(&ba), v(&ba)],
            &[v(&la), v(&la)],
            &mut [vm(r0), vm(r1)],
        ));
        for out in &rows_out {
            assert_bits(&read(&mut b, out, hidden), &want, "fused rows");
        }
    }
}

#[test]
fn int8_hyper_mix_and_collapse_equal_dequantized_float_weights() {
    let (streams, hidden, rank) = (4_usize, 8_usize, 3_usize);
    let width = streams * hidden;
    let norm = data(1, width);
    let inject = data(4, streams * width);
    let (dc, ds) = (codes(rank, width, 2), pow2_scales(rank));
    let (uc, us) = (codes(width, rank, 3), pow2_scales(width));
    let (down_f, up_f) = (dequantized(&dc, &ds, width), dequantized(&uc, &us, rank));
    // BF16 activations only: the int8 kernel fuses each product into its lane and the dequantized float form
    // rounds each product alone; the two agree where code * x is exact (7-bit codes, BF16 inputs).
    for (mode, p) in [BF16_MODE] {
        let g = ok(LowRankHyperGeometry::new(
            streams as u64,
            hidden as u64,
            rank as u64,
            1e-6,
            p,
            StoredDType::F32,
        ));
        for (down_int8, up_int8) in [(true, true), (true, false), (false, true)] {
            let mut b = device(Summation::Parallel);
            let na = allocation(&mut b, &bytes(&norm));
            let ia = allocation(&mut b, &bytes(&inject));
            let float = |b: &mut ReferenceDeviceMemory, f: &[f32]| allocation(b, &bytes(f));
            let da = if down_int8 {
                allocation(&mut b, &code_bytes(&dc))
            } else {
                float(&mut b, &down_f)
            };
            let ua = if up_int8 {
                allocation(&mut b, &code_bytes(&uc))
            } else {
                float(&mut b, &up_f)
            };
            let dsa = allocation(&mut b, &bytes(&ds));
            let usa = allocation(&mut b, &bytes(&us));
            let (df, uf) = (float(&mut b, &down_f), float(&mut b, &up_f));
            let h: Vec<f32> = data(10, width).iter().map(|x| mode.r(*x)).collect();
            let ha = allocation(&mut b, &bytes(&h));
            let (mut m1, mut c1) = (zeros(&mut b, hidden), zeros(&mut b, streams));
            let (mut m2, mut c2) = (zeros(&mut b, hidden), zeros(&mut b, streams));
            ok(b.execute_low_rank_hyper_mix(
                v(&ha),
                LowRankHyperWeights {
                    norm: v(&na),
                    down: v(&da),
                    down_scale: down_int8.then(|| v(&dsa)),
                    up: v(&ua),
                    up_scale: up_int8.then(|| v(&usa)),
                },
                Some(HyperInject {
                    weights: v(&ia),
                    output: vm(&mut c1),
                }),
                g,
                vm(&mut m1),
            ));
            ok(b.execute_low_rank_hyper_mix(
                v(&ha),
                LowRankHyperWeights {
                    norm: v(&na),
                    down: v(&df),
                    down_scale: None,
                    up: v(&uf),
                    up_scale: None,
                },
                Some(HyperInject {
                    weights: v(&ia),
                    output: vm(&mut c2),
                }),
                g,
                vm(&mut m2),
            ));
            let tag = format!("{mode:?} down={down_int8} up={up_int8}");
            let want = read(&mut b, &m2, hidden);
            assert_bits(&read(&mut b, &m1, hidden), &want, &format!("mixed {tag}"));
            let want = read(&mut b, &c2, streams);
            assert_bits(&read(&mut b, &c1, streams), &want, &format!("inject {tag}"));
            let (mut k1, mut k2) = (zeros(&mut b, hidden), zeros(&mut b, hidden));
            ok(b.execute_low_rank_hyper_collapse(
                v(&ha),
                LowRankHyperWeights {
                    norm: v(&na),
                    down: v(&da),
                    down_scale: down_int8.then(|| v(&dsa)),
                    up: v(&ua),
                    up_scale: up_int8.then(|| v(&usa)),
                },
                g,
                vm(&mut k1),
            ));
            ok(b.execute_low_rank_hyper_collapse(
                v(&ha),
                LowRankHyperWeights {
                    norm: v(&na),
                    down: v(&df),
                    down_scale: None,
                    up: v(&uf),
                    up_scale: None,
                },
                g,
                vm(&mut k2),
            ));
            let want = read(&mut b, &k2, hidden);
            assert_bits(
                &read(&mut b, &k1, hidden),
                &want,
                &format!("collapse {tag}"),
            );
        }
    }
}

#[test]
fn int8_ngram_embedding_equals_dequantized_float_weights() {
    let (streams, hidden, embed, kernel, dilation) = (4_usize, 8_usize, 6_usize, 3_usize, 3_usize);
    let width = streams * hidden;
    let (kc, ks) = (codes(width, embed, 5), pow2_scales(width));
    let (vc, vs) = (codes(hidden, embed, 6), pow2_scales(hidden));
    let (key_f, value_f) = (dequantized(&kc, &ks, embed), dequantized(&vc, &vs, embed));
    let norms: Vec<Vec<f32>> = (0..3).map(|i| data(30 + i, width)).collect();
    let conv = data(40, width * kernel);
    // BF16 activations only: the int8 kernel fuses each product into its lane and the dequantized float form
    // rounds each product alone; the two agree where code * x is exact (7-bit codes, BF16 inputs).
    for (mode, p) in [BF16_MODE] {
        let g = ok(NgramEmbeddingGeometry::new(
            streams as u64,
            hidden as u64,
            embed as u64,
            kernel as u64,
            dilation as u64,
            1e-6,
            p,
            StoredDType::F32,
        ));
        let mut b = device(Summation::Sequential);
        let up = |b: &mut ReferenceDeviceMemory, raw: &[u8]| allocation(b, raw);
        let (kq, vq, ksa, vsa) = (
            up(&mut b, &code_bytes(&kc)),
            up(&mut b, &code_bytes(&vc)),
            up(&mut b, &bytes(&ks)),
            up(&mut b, &bytes(&vs)),
        );
        let (kf, vf) = (up(&mut b, &bytes(&key_f)), up(&mut b, &bytes(&value_f)));
        let (n0, n1, n2, cv) = (
            up(&mut b, &bytes(&norms[0])),
            up(&mut b, &bytes(&norms[1])),
            up(&mut b, &bytes(&norms[2])),
            up(&mut b, &bytes(&conv)),
        );
        let history = (kernel - 1) * dilation * width;
        let (mut h1, mut h2) = (zeros(&mut b, history), zeros(&mut b, history));
        for step in 0..4_u32 {
            let bundle: Vec<f32> = data(50 + step, width).iter().map(|x| mode.r(*x)).collect();
            let rows: Vec<f32> = data(60 + step, embed).iter().map(|x| mode.r(*x)).collect();
            let (ba, ra) = (up(&mut b, &bytes(&bundle)), up(&mut b, &bytes(&rows)));
            let (mut o1, mut o2) = (zeros(&mut b, width), zeros(&mut b, width));
            ok(b.execute_ngram_embedding(
                v(&ba),
                v(&ra),
                NgramEmbeddingWeights {
                    key: v(&kq),
                    key_scale: Some(v(&ksa)),
                    value: v(&vq),
                    value_scale: Some(v(&vsa)),
                    norm_key: v(&n0),
                    norm_query: v(&n1),
                    norm_conv: v(&n2),
                    conv: v(&cv),
                },
                g,
                vm(&mut h1),
                vm(&mut o1),
            ));
            ok(b.execute_ngram_embedding(
                v(&ba),
                v(&ra),
                NgramEmbeddingWeights {
                    key: v(&kf),
                    key_scale: None,
                    value: v(&vf),
                    value_scale: None,
                    norm_key: v(&n0),
                    norm_query: v(&n1),
                    norm_conv: v(&n2),
                    conv: v(&cv),
                },
                g,
                vm(&mut h2),
                vm(&mut o2),
            ));
            let want = read(&mut b, &o2, width);
            assert_bits(
                &read(&mut b, &o1, width),
                &want,
                &format!("ngram step {step}"),
            );
            let want = read(&mut b, &h2, history);
            assert_bits(&read(&mut b, &h1, history), &want, "history");
        }
    }
}

#[test]
fn int8_validation_errors_are_typed() {
    let (rows, cols) = (3_usize, 8_usize);
    let (c, s, x) = (codes(rows, cols, 1), scales(rows, 2), data(3, cols));
    let mut b = device(Summation::Sequential);
    let (xa, wa, sa) = (
        allocation(&mut b, &bytes(&x)),
        allocation(&mut b, &code_bytes(&c)),
        allocation(&mut b, &bytes(&s)),
    );
    let short = allocation(&mut b, &bytes(&s[..2]));
    let padded = allocation(&mut b, &vec![0; rows * 4 + 4]);
    let bf16 = allocation(&mut b, &vec![0; rows * cols * 2]);
    let mut out = zeros(&mut b, rows);
    let mut run = |b: &mut ReferenceDeviceMemory,
                   w: DeviceAllocationView<'_, ReferenceAllocation>,
                   sc: Option<DeviceAllocationView<'_, ReferenceAllocation>>,
                   dtype: StoredDType| {
        b.execute_sequential_linear(
            v(&xa),
            w,
            sc,
            cols as u64,
            rows as u64,
            dtype,
            ActivationPrecision::F32,
            vm(&mut out),
        )
    };
    assert!(matches!(
        run(&mut b, v(&wa), None, StoredDType::I8),
        Err(BackendError::UnsupportedLinearDType {
            stored_dtype: StoredDType::I8
        })
    ));
    assert!(matches!(
        run(&mut b, v(&bf16), Some(v(&sa)), StoredDType::Bf16),
        Err(BackendError::UnexpectedLinearRowScales {
            stored_dtype: StoredDType::Bf16
        })
    ));
    assert!(matches!(
        run(&mut b, v(&wa), Some(v(&short)), StoredDType::I8),
        Err(BackendError::LinearByteLengthMismatch {
            span: LinearSpan::RowScales,
            expected: 12,
            actual: 8
        })
    ));
    assert!(matches!(
        run(&mut b, v(&wa), Some(span(&padded, 2, 12)), StoredDType::I8),
        Err(BackendError::LinearSpanMisaligned {
            span: LinearSpan::RowScales,
            offset: 2,
            alignment: 4
        })
    ));
    assert!(matches!(
        run(&mut b, span(&wa, 0, 23), Some(v(&sa)), StoredDType::I8),
        Err(BackendError::LinearByteLengthMismatch {
            span: LinearSpan::Weights,
            ..
        })
    ));
    assert!(matches!(
        LinearGeometry::new(8, 3, StoredDType::I8),
        Err(BackendError::UnsupportedLinearDType {
            stored_dtype: StoredDType::I8
        })
    ));
    let geometry = ok(LinearGeometry::new_sequential(8, 3, StoredDType::I8));
    assert_eq!(geometry.weight_bytes(), 24);
}

#[test]
fn int8_group_without_scales_on_one_segment_is_refused() {
    let (cols, rows) = (8_usize, 2_usize);
    let c = codes(rows, cols, 1);
    let s = scales(rows, 2);
    let mut b = device(Summation::Sequential);
    let (xa, wa, sa) = (
        allocation(&mut b, &bytes(&data(3, cols))),
        allocation(&mut b, &code_bytes(&c)),
        allocation(&mut b, &bytes(&s)),
    );
    let (mut o1, mut o2) = (zeros(&mut b, rows), zeros(&mut b, rows));
    let mut segments = [
        SequentialLinearSegment {
            weights: v(&wa),
            row_scales: Some(v(&sa)),
            output_features: rows as u64,
            output: vm(&mut o1),
        },
        SequentialLinearSegment {
            weights: v(&wa),
            row_scales: None,
            output_features: rows as u64,
            output: vm(&mut o2),
        },
    ];
    let got = b.execute_sequential_linear_group(
        v(&xa),
        &mut segments,
        cols as u64,
        StoredDType::I8,
        ActivationPrecision::F32,
    );
    assert!(matches!(
        got,
        Err(BackendError::UnsupportedLinearDType {
            stored_dtype: StoredDType::I8
        })
    ));
}

#[test]
fn int8_hyper_and_ngram_scale_lengths_are_checked() {
    let mut b = device(Summation::Sequential);
    let g = ok(LowRankHyperGeometry::new(
        2,
        4,
        3,
        1e-6,
        ActivationPrecision::F32,
        StoredDType::F32,
    ));
    assert!(
        LowRankHyperGeometry::new(2, 4, 3, 1e-6, ActivationPrecision::F32, StoredDType::I8)
            .is_err()
    );
    let width = 8;
    let (x, n) = (
        allocation(&mut b, &bytes(&data(1, width))),
        allocation(&mut b, &bytes(&data(2, width))),
    );
    let down = allocation(&mut b, &code_bytes(&codes(3, width, 3)));
    let up = allocation(&mut b, &bytes(&data(4, width * 3)));
    let wrong = allocation(&mut b, &bytes(&[0.5, 0.5]));
    let mut mixed = zeros(&mut b, 4);
    let got = b.execute_low_rank_hyper_mix(
        v(&x),
        LowRankHyperWeights {
            norm: v(&n),
            down: v(&down),
            down_scale: Some(v(&wrong)),
            up: v(&up),
            up_scale: None,
        },
        None,
        g,
        vm(&mut mixed),
    );
    assert!(matches!(
        got,
        Err(BackendError::NumericalSpan {
            operand: NumericalOperand::RowScales,
            expected: 12,
            actual: 8
        })
    ));
}

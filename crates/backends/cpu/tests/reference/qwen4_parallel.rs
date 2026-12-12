//! `Summation::Parallel` on the CPU reference device against the independent
//! oracle implementation of the same order.
use crate::support::{allocation, assert_bits, bytes, data, floats};
use atlas_backend::*;
use atlas_backend_cpu::*;
use atlas_core::{ActivationPrecision, SUMMATION_GROUP, SUMMATION_LANES, StoredDType, Summation};
use atlas_oracle::qwen4::config::{LayerKind, Qwen4Config};
use atlas_oracle::qwen4::hyper_connection::{HyperWeights, hyper_mix};
use atlas_oracle::qwen4::math::{self, Mat, Precision};
use atlas_testkit::ok;

const MODES: [(Precision, ActivationPrecision); 2] = [
    (Precision::Bf16, ActivationPrecision::Bf16),
    (Precision::F32, ActivationPrecision::F32),
];
const LENGTHS: [usize; 10] = [1, 7, 8, 9, 255, 256, 257, 2048, 8192, 8193];

fn device(order: Summation) -> ReferenceDeviceMemory {
    let mut b = ReferenceDeviceMemory::new();
    b.set_summation(order);
    b
}

fn mat(rows: usize, cols: usize, seed: u32) -> Mat {
    let v: Vec<f32> = data(seed, rows * cols).iter().map(|x| x * 0.3).collect();
    Mat::from_f32(rows, cols, &v)
}

fn weight_bytes(m: &Mat, dtype: StoredDType) -> Vec<u8> {
    match dtype {
        StoredDType::F32 => m
            .data
            .iter()
            .flat_map(|b| (f32::from_bits(u32::from(*b) << 16)).to_le_bytes())
            .collect(),
        _ => m.data.iter().flat_map(|b| b.to_le_bytes()).collect(),
    }
}

fn v(a: &ReferenceAllocation) -> DeviceAllocationView<'_, ReferenceAllocation> {
    ok(DeviceAllocationView::new(a, 0, a.byte_len()))
}

fn vm(a: &mut ReferenceAllocation) -> DeviceAllocationViewMut<'_, ReferenceAllocation> {
    let n = a.byte_len();
    ok(DeviceAllocationViewMut::new(a, 0, n))
}

fn read(b: &mut ReferenceDeviceMemory, a: &ReferenceAllocation, n: usize) -> Vec<f32> {
    ok(b.wait());
    floats(&ok(b.read_allocation_bytes(a, 0, n as u64 * 4)))
}

fn zeros(b: &mut ReferenceDeviceMemory, n: usize) -> ReferenceAllocation {
    allocation(b, &vec![0; n * 4])
}

fn linear(
    b: &mut ReferenceDeviceMemory,
    x: &[f32],
    w: &Mat,
    dtype: StoredDType,
    p: ActivationPrecision,
) -> Vec<f32> {
    let xa = allocation(b, &bytes(x));
    let wa = allocation(b, &weight_bytes(w, dtype));
    let mut out = zeros(b, w.rows);
    ok(b.execute_sequential_linear(
        v(&xa),
        v(&wa),
        None,
        w.cols as u64,
        w.rows as u64,
        dtype,
        p,
        vm(&mut out),
    ));
    read(b, &out, w.rows)
}

#[test]
fn lanes_are_a_power_of_two() {
    assert!(SUMMATION_LANES.is_power_of_two());
    assert_eq!(SUMMATION_GROUP, 8);
}

#[test]
fn oracle_parallel_sum_matches_a_plain_lane_model_on_random_terms() {
    for n in LENGTHS {
        let terms = data(n as u32, n);
        let mut lanes = [0.0_f32; SUMMATION_LANES];
        for (k, t) in terms.iter().enumerate() {
            lanes[(k / SUMMATION_GROUP) % SUMMATION_LANES] += t;
        }
        let mut width = SUMMATION_LANES;
        while width > 1 {
            width /= 2;
            for j in 0..width {
                lanes[j] = lanes[2 * j] + lanes[2 * j + 1];
            }
        }
        assert_eq!(
            math::parallel_sum(&terms).to_bits(),
            lanes[0].to_bits(),
            "n={n}"
        );
    }
}

#[test]
fn parallel_linear_matches_oracle_for_bf16_and_f32_weights() {
    for (mode, p) in MODES {
        for dtype in [StoredDType::Bf16, StoredDType::F32] {
            for n in LENGTHS {
                let w = mat(3, n, 5 + n as u32);
                let x: Vec<f32> = data(9 + n as u32, n).iter().map(|x| mode.r(*x)).collect();
                let mut b = device(Summation::Parallel);
                let got = linear(&mut b, &x, &w, dtype, p);
                let want = w.linear(&x, mode, math::Summation::Parallel);
                assert_bits(&got, &want, &format!("{dtype:?} n={n}"));
            }
        }
    }
}

#[test]
fn sequential_stays_the_default_and_differs_from_parallel_on_long_rows() {
    let b = ReferenceDeviceMemory::new();
    assert_eq!(b.summation(), Summation::Sequential);
    let (w, x) = (mat(4, 2048, 3), data(4, 2048));
    let p = ActivationPrecision::F32;
    let sequential = linear(
        &mut device(Summation::Sequential),
        &x,
        &w,
        StoredDType::Bf16,
        p,
    );
    let oracle = w.linear(&x, Precision::F32, math::Summation::Sequential);
    assert_bits(&sequential, &oracle, "sequential");
    let parallel = linear(
        &mut device(Summation::Parallel),
        &x,
        &w,
        StoredDType::Bf16,
        p,
    );
    assert!(
        parallel
            .iter()
            .zip(&sequential)
            .any(|(a, b)| a.to_bits() != b.to_bits()),
        "the two orders should round differently somewhere"
    );
}

/// All-ones weights make every term the activation itself.
fn ones_linear(order: Summation, terms: &[f32]) -> f32 {
    let w = Mat::from_f32(1, terms.len(), &vec![1.0; terms.len()]);
    let mut b = device(order);
    linear(
        &mut b,
        terms,
        &w,
        StoredDType::Bf16,
        ActivationPrecision::F32,
    )[0]
}

#[test]
fn hand_computed_order_cases() {
    // Two groups of eight land in lanes 0 and 1: 2^24 absorbs its seven ones, the
    // second lane sums its eight, and the tree adds them. One chain absorbs all.
    let big = 16_777_216.0_f32;
    let mut terms = vec![1.0_f32; 16];
    terms[0] = big;
    assert_eq!(ones_linear(Summation::Parallel, &terms), big + 8.0);
    assert_eq!(ones_linear(Summation::Sequential, &terms), big);
    assert_eq!(math::parallel_sum(&terms), big + 8.0);
    // Groups 0..3 hold 2^24, 1, 1, 1 (zeros elsewhere): the pairwise tree gives
    // (2^24 + 1) + (1 + 1) = 2^24 + 2, a left-to-right fold of the lanes gives 2^24.
    let mut spread = vec![0.0_f32; 4 * SUMMATION_GROUP];
    spread[0] = big;
    spread[SUMMATION_GROUP] = 1.0;
    spread[2 * SUMMATION_GROUP] = 1.0;
    spread[3 * SUMMATION_GROUP] = 1.0;
    assert_eq!(ones_linear(Summation::Parallel, &spread), big + 2.0);
    assert_eq!(math::parallel_sum(&spread), big + 2.0);
    // A lane wraps around after SUMMATION_LANES groups.
    let mut wrap = vec![0.0_f32; (SUMMATION_LANES + 1) * SUMMATION_GROUP];
    wrap[0] = big;
    wrap[SUMMATION_LANES * SUMMATION_GROUP] = 1.0;
    assert_eq!(ones_linear(Summation::Parallel, &wrap), big);
    wrap[SUMMATION_GROUP] = 2.0;
    assert_eq!(ones_linear(Summation::Parallel, &wrap), big + 2.0);
}

#[test]
fn parallel_linear_group_matches_ungrouped_parallel_linears() {
    let (cols, p) = (300, ActivationPrecision::F32);
    let x = data(2, cols);
    let (w1, w2) = (mat(5, cols, 11), mat(3, cols, 12));
    let mut b = device(Summation::Parallel);
    let xa = allocation(&mut b, &bytes(&x));
    let wa1 = allocation(&mut b, &weight_bytes(&w1, StoredDType::Bf16));
    let wa2 = allocation(&mut b, &weight_bytes(&w2, StoredDType::Bf16));
    let (mut o1, mut o2) = (zeros(&mut b, 5), zeros(&mut b, 3));
    let mut segments = [
        SequentialLinearSegment {
            weights: v(&wa1),
            row_scales: None,
            output_features: 5,
            output: vm(&mut o1),
        },
        SequentialLinearSegment {
            weights: v(&wa2),
            row_scales: None,
            output_features: 3,
            output: vm(&mut o2),
        },
    ];
    ok(b.execute_sequential_linear_group(v(&xa), &mut segments, cols as u64, StoredDType::Bf16, p));
    assert_bits(
        &read(&mut b, &o1, 5),
        &w1.linear(&x, Precision::F32, math::Summation::Parallel),
        "first",
    );
    assert_bits(
        &read(&mut b, &o2, 3),
        &w2.linear(&x, Precision::F32, math::Summation::Parallel),
        "second",
    );
}

#[test]
fn parallel_glu_linear_gated_add_uses_the_parallel_projection() {
    let (inter, hidden) = (300, 6);
    let (gate, up) = (data(1, inter), data(2, inter));
    let w = mat(hidden, inter, 13);
    let (base, logit) = (data(3, hidden), [0.7_f32]);
    let silu = |x: f32| x * (1.0 / (1.0 + (-x).exp()));
    let activation: Vec<f32> = gate.iter().zip(&up).map(|(g, u)| silu(*g) * u).collect();
    let projected = w.linear(&activation, Precision::F32, math::Summation::Parallel);
    let scale = 1.0 / (1.0 + (-logit[0]).exp());
    let want: Vec<f32> = base
        .iter()
        .zip(&projected)
        .map(|(b, p)| b + scale * p)
        .collect();
    let mut b = device(Summation::Parallel);
    let (ga, ua) = (
        allocation(&mut b, &bytes(&gate)),
        allocation(&mut b, &bytes(&up)),
    );
    let wa = allocation(&mut b, &weight_bytes(&w, StoredDType::Bf16));
    let (ba, la) = (
        allocation(&mut b, &bytes(&base)),
        allocation(&mut b, &bytes(&logit)),
    );
    let mut out = zeros(&mut b, hidden);
    ok(b.execute_glu_linear_gated_add(
        v(&ga),
        v(&ua),
        v(&wa),
        None,
        inter as u64,
        hidden as u64,
        StoredDType::Bf16,
        ActivationPrecision::F32,
        v(&ba),
        v(&la),
        vm(&mut out),
    ));
    assert_bits(&read(&mut b, &out, hidden), &want, "glu gated add");
}

fn hyper_config() -> Qwen4Config {
    Qwen4Config {
        vocab_size: 100,
        hidden: 8,
        hc_count: 4,
        hc_lowrank: 3,
        eps: 1e-6,
        layers: vec![LayerKind::LinearAttention],
        heads: 4,
        kv_heads: 2,
        head_dim: 8,
        rope_theta: 1e7,
        rotary_dim: 4,
        gdn_key_heads: 2,
        gdn_value_heads: 4,
        gdn_key_dim: 4,
        gdn_value_dim: 4,
        gdn_conv_kernel: 4,
        experts: 4,
        experts_per_token: 2,
        norm_topk: true,
        moe_inter: 4,
        shared_inter: 4,
        ple_layers: vec![],
        ple_embed_dim: 6,
        ple_conv_kernel: 3,
        ngram_size: 3,
        heads_per_ngram: 1,
        ngram_vocab_base: 50,
        ngram_shards: 1,
        seed: 7,
        eos: 1,
        max_context: 32,
    }
}

#[test]
fn parallel_hyper_mix_matches_oracle() {
    let cfg = hyper_config();
    let width = cfg.stream_width();
    for (mode, p) in MODES {
        let norm_mat = Mat::from_f32(1, width, &data(1, width));
        let norm: Vec<f32> = norm_mat
            .data
            .iter()
            .map(|b| f32::from_bits(u32::from(*b) << 16))
            .collect();
        let (down, up, inject) = (mat(3, width, 2), mat(width, 3, 3), mat(4, width, 4));
        let w = HyperWeights {
            norm,
            down: down.clone(),
            up: up.clone(),
            inject: Some(inject.clone()),
        };
        let mut b = device(Summation::Parallel);
        let g = ok(LowRankHyperGeometry::new(
            4,
            8,
            3,
            cfg.eps,
            p,
            StoredDType::Bf16,
        ));
        let na = allocation(&mut b, &weight_bytes(&norm_mat, StoredDType::Bf16));
        let da = allocation(&mut b, &weight_bytes(&down, StoredDType::Bf16));
        let ua = allocation(&mut b, &weight_bytes(&up, StoredDType::Bf16));
        let ia = allocation(&mut b, &weight_bytes(&inject, StoredDType::Bf16));
        for step in 0..4 {
            let h: Vec<f32> = data(10 + step, width).iter().map(|x| mode.r(*x)).collect();
            let want = hyper_mix(&cfg, &w, &h, true, mode, math::Summation::Parallel);
            let ha = allocation(&mut b, &bytes(&h));
            let (mut mixed, mut coefficients) = (zeros(&mut b, 8), zeros(&mut b, 4));
            ok(b.execute_low_rank_hyper_mix(
                v(&ha),
                LowRankHyperWeights {
                    norm: v(&na),
                    down: v(&da),
                    down_scale: None,
                    up: v(&ua),
                    up_scale: None,
                },
                Some(HyperInject {
                    weights: v(&ia),
                    output: vm(&mut coefficients),
                }),
                g,
                vm(&mut mixed),
            ));
            assert_bits(&read(&mut b, &mixed, 8), &want.mixed, "mixed");
            assert_bits(&read(&mut b, &coefficients, 4), &want.inject, "inject");
        }
    }
}

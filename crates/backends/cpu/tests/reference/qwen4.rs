use crate::support::{allocation, assert_bits, bytes, data, floats, widened};
use atlas_backend::*;
use atlas_backend_cpu::*;
use atlas_core::{ActivationPrecision, StoredDType};
use atlas_oracle::qwen4::attention::{AttentionWeights, KvCache, attention_step};
use atlas_oracle::qwen4::config::{LayerKind, Qwen4Config};
use atlas_oracle::qwen4::gated_delta_net::{GdnState, GdnWeights, gdn_step};
use atlas_oracle::qwen4::hyper_connection::{HyperWeights, hyper_mix, hyper_residual};
use atlas_oracle::qwen4::math::{Mat, Precision, Summation};
use atlas_oracle::qwen4::ple::{PleState, PleWeights, ple_apply};
use atlas_oracle::qwen4::ple_hash::PleHash;
use atlas_testkit::ok;

const MODES: [(Precision, ActivationPrecision); 2] = [
    (Precision::Bf16, ActivationPrecision::Bf16),
    (Precision::F32, ActivationPrecision::F32),
];
const STEPS: usize = 8;

fn config() -> Qwen4Config {
    Qwen4Config {
        vocab_size: 100,
        hidden: 8,
        hc_count: 4,
        hc_lowrank: 3,
        eps: 1e-6,
        layers: vec![LayerKind::LinearAttention, LayerKind::FullAttention],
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
        ple_layers: vec![0],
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

fn mat(rows: usize, cols: usize, seed: u32) -> Mat {
    let v: Vec<f32> = data(seed, rows * cols).iter().map(|x| x * 0.3).collect();
    Mat::from_f32(rows, cols, &v)
}

fn mat_bytes(m: &Mat) -> Vec<u8> {
    m.data.iter().flat_map(|b| b.to_le_bytes()).collect()
}

/// A BF16-representable small vector (as the checkpoint stores it) and its bytes.
fn small(len: usize, seed: u32) -> (Vec<f32>, Vec<u8>) {
    let m = Mat::from_f32(1, len, &data(seed, len));
    let values: Vec<f32> = m
        .data
        .iter()
        .map(|b| f32::from_bits(u32::from(*b) << 16))
        .collect();
    (values, mat_bytes(&m))
}

struct Rig {
    b: ReferenceDeviceMemory,
}

impl Rig {
    fn new() -> Self {
        Self {
            b: ReferenceDeviceMemory::new(),
        }
    }
    fn up(&mut self, raw: &[u8]) -> ReferenceAllocation {
        allocation(&mut self.b, raw)
    }
    fn zeros(&mut self, n: usize) -> ReferenceAllocation {
        allocation(&mut self.b, &vec![0; n * 4])
    }
    fn read(&mut self, a: &ReferenceAllocation, n: usize) -> Vec<f32> {
        ok(self.b.wait());
        floats(&ok(self.b.read_allocation_bytes(a, 0, n as u64 * 4)))
    }

    /// The first `n` elements of a stored attention row span, widened to F32.
    fn read_stored(
        &mut self,
        a: &ReferenceAllocation,
        n: usize,
        p: ActivationPrecision,
    ) -> Vec<f32> {
        ok(self.b.wait());
        let raw = ok(self
            .b
            .read_allocation_bytes(a, 0, n as u64 * p.stored_bytes()));
        widened(&raw, p)
    }
}

fn v(a: &ReferenceAllocation) -> DeviceAllocationView<'_, ReferenceAllocation> {
    ok(DeviceAllocationView::new(a, 0, a.byte_len()))
}

fn vm(a: &mut ReferenceAllocation) -> DeviceAllocationViewMut<'_, ReferenceAllocation> {
    let n = a.byte_len();
    ok(DeviceAllocationViewMut::new(a, 0, n))
}

fn linear(r: &mut Rig, x: &[f32], w: &Mat, p: ActivationPrecision) -> Vec<f32> {
    let (xa, wa) = (r.up(&bytes(x)), r.up(&mat_bytes(w)));
    let mut out = r.zeros(w.rows);
    ok(r.b.execute_sequential_linear(
        v(&xa),
        v(&wa),
        None,
        w.cols as u64,
        w.rows as u64,
        StoredDType::Bf16,
        p,
        vm(&mut out),
    ));
    r.read(&out, w.rows)
}

#[test]
fn sequential_linear_matches_oracle() {
    let mut r = Rig::new();
    for (mode, p) in MODES {
        let w = mat(7, 300, 3);
        let x = data(4, 300);
        assert_bits(
            &linear(&mut r, &x, &w, p),
            &w.linear(&x, mode, Summation::Sequential),
            "linear",
        );
        let rows = w.linear_rows(2, 3, &x, mode, Summation::Sequential);
        let (xa, wa) = (r.up(&bytes(&x)), r.up(&mat_bytes(&w)));
        let mut out = r.zeros(3);
        let span = ok(DeviceAllocationView::new(&wa, 2 * 300 * 2, 3 * 300 * 2));
        ok(r.b.execute_sequential_linear(
            v(&xa),
            span,
            None,
            300,
            3,
            StoredDType::Bf16,
            p,
            vm(&mut out),
        ));
        assert_bits(&r.read(&out, 3), &rows, "row range");
    }
}

#[test]
fn hyper_mix_combine_collapse_match_oracle() {
    let cfg = config();
    let width = cfg.stream_width();
    for (mode, p) in MODES {
        let (norm, norm_b) = small(width, 1);
        let (down, up, inject) = (mat(3, width, 2), mat(width, 3, 3), mat(4, width, 4));
        let w = HyperWeights {
            norm,
            down: down.clone(),
            up: up.clone(),
            inject: Some(inject.clone()),
        };
        let mut r = Rig::new();
        let g = ok(LowRankHyperGeometry::new(
            4,
            8,
            3,
            cfg.eps,
            p,
            StoredDType::Bf16,
        ));
        let (na, da, ua, ia) = (
            r.up(&norm_b),
            r.up(&mat_bytes(&down)),
            r.up(&mat_bytes(&up)),
            r.up(&mat_bytes(&inject)),
        );
        for step in 0..STEPS {
            let h: Vec<f32> = data(10 + step as u32, width)
                .iter()
                .map(|x| mode.r(*x))
                .collect();
            let expected = hyper_mix(&cfg, &w, &h, true, mode, Summation::Sequential);
            let ha = r.up(&bytes(&h));
            let (mut mixed, mut coefficients) = (r.zeros(8), r.zeros(4));
            let weights = || LowRankHyperWeights {
                norm: v(&na),
                down: v(&da),
                down_scale: None,
                up: v(&ua),
                up_scale: None,
            };
            ok(r.b.execute_low_rank_hyper_mix(
                v(&ha),
                weights(),
                Some(HyperInject {
                    weights: v(&ia),
                    output: vm(&mut coefficients),
                }),
                g,
                vm(&mut mixed),
            ));
            assert_bits(&r.read(&mixed, 8), &expected.mixed, "mixed");
            assert_bits(&r.read(&coefficients, 4), &expected.inject, "inject");
            let block = data(30 + step as u32, 8);
            let (ba, mut out) = (r.up(&bytes(&block)), r.zeros(width));
            ok(r.b.execute_low_rank_hyper_combine(
                v(&ha),
                v(&ba),
                v(&coefficients),
                g,
                vm(&mut out),
            ));
            let want = hyper_residual(&cfg, &h, &block, &expected.inject, mode);
            assert_bits(&r.read(&out, width), &want, "combine");
            let no_inject = HyperWeights {
                inject: None,
                ..w.clone()
            };
            let collapsed = hyper_mix(&cfg, &no_inject, &h, false, mode, Summation::Sequential);
            let mut final_out = r.zeros(8);
            ok(r.b.execute_low_rank_hyper_collapse(v(&ha), weights(), g, vm(&mut final_out)));
            assert_bits(&r.read(&final_out, 8), &collapsed.mixed, "collapse");
        }
    }
}

#[test]
fn gated_delta_net_matches_oracle_over_steps() {
    let cfg = config();
    for (mode, p) in MODES {
        let (conv, conv_b) = small(32 * 4, 5);
        let (a_log, a_b) = small(4, 6);
        let (dt_bias, dt_b) = small(4, 7);
        let (norm, norm_b) = small(4, 8);
        let w = GdnWeights {
            in_proj_qkv: mat(32, 8, 11),
            in_proj_z: mat(16, 8, 12),
            in_proj_b: mat(4, 8, 13),
            in_proj_a: mat(4, 8, 14),
            conv,
            a_log,
            dt_bias,
            norm,
            out_proj: mat(8, 16, 15),
        };
        let mut state = GdnState::new(&cfg);
        let mut r = Rig::new();
        let g = ok(GatedDeltaNetGeometry::new(
            2,
            4,
            4,
            4,
            4,
            1e-6,
            cfg.eps,
            p,
            StoredDType::Bf16,
        ));
        let (ca, aa, da, na) = (r.up(&conv_b), r.up(&a_b), r.up(&dt_b), r.up(&norm_b));
        let (mut conv_state, mut recurrent) = (r.zeros(32 * 3), r.zeros(4 * 4 * 4));
        for step in 0..STEPS {
            let x: Vec<f32> = data(40 + step as u32, 8)
                .iter()
                .map(|x| mode.r(*x))
                .collect();
            let expected = gdn_step(&cfg, &w, &mut state, &x, mode, Summation::Sequential);
            let qkv = linear(&mut r, &x, &w.in_proj_qkv, p);
            let z = linear(&mut r, &x, &w.in_proj_z, p);
            let b = linear(&mut r, &x, &w.in_proj_b, p);
            let a = linear(&mut r, &x, &w.in_proj_a, p);
            let (qa, za, ba, aa_in) = (
                r.up(&bytes(&qkv)),
                r.up(&bytes(&z)),
                r.up(&bytes(&b)),
                r.up(&bytes(&a)),
            );
            let mut gated = r.zeros(16);
            ok(r.b.execute_gated_delta_net(
                GatedDeltaNetInputs {
                    qkv: v(&qa),
                    z: v(&za),
                    beta: v(&ba),
                    alpha: v(&aa_in),
                },
                GatedDeltaNetWeights {
                    conv: v(&ca),
                    a_log: v(&aa),
                    dt_bias: v(&da),
                    norm: v(&na),
                },
                g,
                GatedDeltaNetState {
                    conv: vm(&mut conv_state),
                    recurrent: vm(&mut recurrent),
                },
                vm(&mut gated),
            ));
            let heads = r.read(&gated, 16);
            let out = linear(&mut r, &heads, &w.out_proj, p);
            assert_bits(&out, &expected, &format!("gdn step {step}"));
            assert_bits(&r.read(&recurrent, 64), &state.s, "recurrent state");
            assert_bits(&r.read(&conv_state, 96), &state.conv, "conv tail");
        }
    }
}

#[test]
fn grouped_attention_matches_oracle_over_steps() {
    let cfg = config();
    for (mode, p) in MODES {
        let (q_norm, qn_b) = small(8, 21);
        let (k_norm, kn_b) = small(8, 22);
        let w = AttentionWeights {
            q_proj: mat(64, 8, 23),
            k_proj: mat(16, 8, 24),
            v_proj: mat(16, 8, 25),
            o_proj: mat(8, 32, 26),
            q_norm,
            k_norm,
        };
        let mut cache = KvCache::default();
        let mut r = Rig::new();
        let g = ok(GroupedAttentionGeometry::new(
            4,
            2,
            8,
            4,
            cfg.eps,
            cfg.rope_theta,
            32,
            p,
            StoredDType::Bf16,
        ));
        let (qn, kn) = (r.up(&qn_b), r.up(&kn_b));
        let cache_bytes = ok(g.cache_bytes()) as usize;
        assert_eq!(cache_bytes, 32 * 16 * p.stored_bytes() as usize);
        let (mut keys, mut values) = (r.up(&vec![0; cache_bytes]), r.up(&vec![0; cache_bytes]));
        for step in 0..STEPS {
            let x: Vec<f32> = data(50 + step as u32, 8)
                .iter()
                .map(|x| mode.r(*x))
                .collect();
            let expected =
                attention_step(&cfg, &w, &mut cache, &x, step, mode, Summation::Sequential);
            let qg = linear(&mut r, &x, &w.q_proj, p);
            let k = linear(&mut r, &x, &w.k_proj, p);
            let val = linear(&mut r, &x, &w.v_proj, p);
            let (qa, ka, va) = (r.up(&bytes(&qg)), r.up(&bytes(&k)), r.up(&bytes(&val)));
            let mut out = r.zeros(32);
            ok(r.b.execute_grouped_attention(
                GroupedAttentionInputs {
                    gated_query: v(&qa),
                    key: v(&ka),
                    value: v(&va),
                },
                GroupedAttentionNorms {
                    query: v(&qn),
                    key: v(&kn),
                },
                g,
                step as u64,
                GroupedAttentionCache {
                    keys: vm(&mut keys),
                    values: vm(&mut values),
                },
                vm(&mut out),
            ));
            let heads = r.read(&out, 32);
            let got = linear(&mut r, &heads, &w.o_proj, p);
            assert_bits(&got, &expected, &format!("attention step {step}"));
        }
        let (stored, want) = (r.read_stored(&keys, 8 * 16, p), &cache.k);
        assert_bits(&stored, want, "key cache");
    }
}

#[test]
fn ngram_embedding_matches_oracle_over_steps() {
    let cfg = config();
    let width = cfg.stream_width();
    for (mode, p) in MODES {
        let (nk, nk_b) = small(width, 31);
        let (nq, nq_b) = small(width, 32);
        let (nc, nc_b) = small(width, 33);
        let (conv, conv_b) = small(width * 3, 34);
        let w = PleWeights {
            key_proj: mat(width, 6, 35),
            value_proj: mat(8, 6, 36),
            norm_key: nk,
            norm_query: nq,
            norm_conv: nc,
            conv,
            hash: PleHash::new(&cfg, 0),
        };
        let mut state = PleState::new(&cfg);
        let mut r = Rig::new();
        let g = ok(NgramEmbeddingGeometry::new(
            4,
            8,
            6,
            3,
            3,
            cfg.eps,
            p,
            StoredDType::Bf16,
        ));
        let (ka, va) = (
            r.up(&mat_bytes(&w.key_proj)),
            r.up(&mat_bytes(&w.value_proj)),
        );
        let (a, b, c, d) = (r.up(&nk_b), r.up(&nq_b), r.up(&nc_b), r.up(&conv_b));
        let mut history = r.zeros(2 * 3 * width);
        for step in 0..STEPS {
            let h: Vec<f32> = data(60 + step as u32, width)
                .iter()
                .map(|x| mode.r(*x))
                .collect();
            let rows: Vec<f32> = data(70 + step as u32, 6)
                .iter()
                .map(|x| mode.r(*x))
                .collect();
            let expected = ple_apply(&cfg, &w, &mut state, &h, &rows, mode);
            let (ha, ra) = (r.up(&bytes(&h)), r.up(&bytes(&rows)));
            let mut out = r.zeros(width);
            ok(r.b.execute_ngram_embedding(
                v(&ha),
                v(&ra),
                NgramEmbeddingWeights {
                    key: v(&ka),
                    key_scale: None,
                    value: v(&va),
                    value_scale: None,
                    norm_key: v(&a),
                    norm_query: v(&b),
                    norm_conv: v(&c),
                    conv: v(&d),
                },
                g,
                vm(&mut history),
                vm(&mut out),
            ));
            assert_bits(
                &r.read(&out, width),
                &expected,
                &format!("ngram step {step}"),
            );
            assert_bits(&r.read(&history, state.hist.len()), &state.hist, "history");
        }
    }
}

#[test]
fn rounded_elementwise_matches_formulas() {
    let mut r = Rig::new();
    let (g, u, acc0) = (data(1, 9), data(2, 9), data(3, 9));
    for (mode, p) in MODES {
        let (ga, ua, aa) = (r.up(&bytes(&g)), r.up(&bytes(&u)), r.up(&bytes(&acc0)));
        let mut glu = r.zeros(9);
        ok(r.b.execute_rounded_glu(v(&ga), v(&ua), 9, p, vm(&mut glu)));
        let silu = |x: f32| x * (1.0 / (1.0 + (-x).exp()));
        let want: Vec<f32> = g
            .iter()
            .zip(&u)
            .map(|(a, b)| mode.r(mode.r(silu(*a)) * b))
            .collect();
        assert_bits(&r.read(&glu, 9), &want, "glu");
        let mut acc = r.up(&bytes(&acc0));
        ok(r.b.execute_rounded_weighted_accumulate(v(&ga), 0.3, 9, p, vm(&mut acc)));
        let want: Vec<f32> = acc0
            .iter()
            .zip(&g)
            .map(|(a, c)| mode.r(a + mode.r(c * 0.3)))
            .collect();
        assert_bits(&r.read(&acc, 9), &want, "accumulate");
        let mut sum = r.zeros(9);
        ok(r.b.execute_rounded_add(v(&ga), v(&ua), 9, p, vm(&mut sum)));
        let want: Vec<f32> = g.iter().zip(&u).map(|(a, b)| mode.r(a + b)).collect();
        assert_bits(&r.read(&sum, 9), &want, "add");
        let logit = r.up(&bytes(&[0.7]));
        let mut gated = r.zeros(9);
        ok(r.b.execute_rounded_gated_add(v(&aa), v(&ga), v(&logit), 9, p, vm(&mut gated)));
        let gate = mode.r(1.0 / (1.0 + (-0.7_f32).exp()));
        let want: Vec<f32> = acc0
            .iter()
            .zip(&g)
            .map(|(a, c)| mode.r(a + mode.r(gate * c)))
            .collect();
        assert_bits(&r.read(&gated, 9), &want, "gated add");
    }
}

#[test]
fn geometry_and_span_errors_are_typed() {
    let mut r = Rig::new();
    let (x, w) = (r.up(&bytes(&[1.0; 4])), r.up(&[0; 8]));
    let mut out = r.zeros(2);
    let wrong = r.b.execute_sequential_linear(
        v(&x),
        v(&w),
        None,
        4,
        2,
        StoredDType::Bf16,
        ActivationPrecision::F32,
        vm(&mut out),
    );
    assert!(matches!(
        wrong,
        Err(BackendError::LinearByteLengthMismatch { .. })
    ));
    assert!(
        LowRankHyperGeometry::new(4, 8, 3, 0.0, ActivationPrecision::F32, StoredDType::Bf16)
            .is_err()
    );
    assert!(
        GroupedAttentionGeometry::new(
            4,
            3,
            8,
            4,
            1e-6,
            1e7,
            8,
            ActivationPrecision::F32,
            StoredDType::F32
        )
        .is_err()
    );
}

#[test]
fn ngram_rows_hash_and_segment_reset() {
    let tables = NgramHashTables {
        multipliers: &[3, 5, 7],
        head_sizes: &[11, 13],
        head_offsets: &[0, 11],
        ngram_size: 3,
        eos_token: 1,
    };
    let rows = ok(ngram_row_indices(tables, &[1, 1, 20, 21, 22]));
    assert_eq!(
        rows,
        vec![
            ((22 * 3) ^ (21 * 5)) as u64 % 11,
            11 + ((22 * 3) ^ (21 * 5) ^ (20 * 7)) as u64 % 13
        ]
    );
    let reset = ok(ngram_row_indices(tables, &[1, 1, 20, 1, 22]));
    assert_eq!(reset[0], ((22 * 3) ^ 5) as u64 % 11);
    assert!(ngram_row_indices(tables, &[]).is_err());
}

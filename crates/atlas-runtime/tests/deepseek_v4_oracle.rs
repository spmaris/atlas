#[path = "support/deepseek_v4_oracle/mod.rs"]
mod oracle;

use std::collections::BTreeMap;

use oracle::config::{ModelArgs, NumericsMode, OracleSettings, ScoreFunc};
use oracle::error::OracleError;
use oracle::formats;
use oracle::model::{self, ForwardOptions, ForwardOutput};
use oracle::ops;
use oracle::safetensors::{Checkpoint, ShardHeader, TensorSpec, write_safetensors};
use oracle::summary::{self, Stage, StageValue};
use oracle::synthetic;

fn close(a: f32, b: f32, tol: f32) -> bool {
    (a - b).abs() <= tol
}

fn assert_close(actual: &[f32], expected: &[f32], tol: f32) {
    assert_eq!(actual.len(), expected.len(), "length mismatch");
    for (i, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(close(*a, *e, tol), "index {i}: actual {a} expected {e}");
    }
}

#[test]
fn e4m3_decode_landmarks_and_all_256_codes() {
    assert_eq!(formats::e4m3_decode(0x00), 0.0);
    assert!(formats::e4m3_decode(0x00).is_sign_positive());
    assert_eq!(formats::e4m3_decode(0x80), 0.0);
    assert!(formats::e4m3_decode(0x80).is_sign_negative());
    assert_eq!(formats::e4m3_decode(0x01), 2.0_f32.powi(-9));
    assert_eq!(formats::e4m3_decode(0x07), 0.875 * 2.0_f32.powi(-6));
    assert_eq!(formats::e4m3_decode(0x08), 2.0_f32.powi(-6));
    assert_eq!(formats::e4m3_decode(0x38), 1.0);
    assert_eq!(formats::e4m3_decode(0x40), 2.0);
    assert_eq!(formats::e4m3_decode(0x7E), 448.0);
    assert_eq!(formats::e4m3_decode(0xFE), -448.0);
    assert!(formats::e4m3_decode(0x7F).is_nan());
    assert!(formats::e4m3_decode(0xFF).is_nan());

    let mut nan_count = 0;
    let mut previous = -1.0_f32;
    for code in 0_u16..=255 {
        let value = formats::e4m3_decode(code as u8);
        if value.is_nan() {
            nan_count += 1;
            continue;
        }
        assert!(value.abs() <= 448.0);
        if code < 0x80 {
            assert!(
                value > previous || code == 0,
                "codes are strictly increasing"
            );
            previous = value;
        }
    }
    assert_eq!(nan_count, 2);
}

#[test]
fn e4m3_encode_round_trips_every_finite_code() {
    for code in 0_u16..=255 {
        let code = code as u8;
        let value = formats::e4m3_decode(code);
        if value.is_nan() {
            continue;
        }
        assert_eq!(formats::e4m3_encode(value), code, "code {code:#04x}");
    }
}

#[test]
fn e4m3_encode_rounds_to_nearest_even_and_saturates() {
    // Exact midpoint between 1.0 (0x38) and 1.125 (0x39): ties to even code.
    assert_eq!(formats::e4m3_encode(1.0625), 0x38);
    // Exact midpoint between 1.125 (0x39) and 1.25 (0x3A): ties to even code.
    assert_eq!(formats::e4m3_encode(1.1875), 0x3A);
    // Just above / below a midpoint.
    assert_eq!(formats::e4m3_encode(1.0625 + 1e-4), 0x39);
    assert_eq!(formats::e4m3_encode(1.0625 - 1e-4), 0x38);
    // Subnormal midpoints: 2^-10 is half of the smallest subnormal -> 0 (even);
    // 3 * 2^-10 is between 0x01 and 0x02 -> 0x02 (even).
    assert_eq!(formats::e4m3_encode(2.0_f32.powi(-10)), 0x00);
    assert_eq!(formats::e4m3_encode(3.0 * 2.0_f32.powi(-10)), 0x02);
    assert_eq!(formats::e4m3_encode(1e-10), 0x00);
    assert_eq!(formats::e4m3_encode(-1e-10), 0x80);
    // Saturation (satfinite) instead of NaN.
    assert_eq!(formats::e4m3_encode(448.0), 0x7E);
    assert_eq!(formats::e4m3_encode(464.0), 0x7E);
    assert_eq!(formats::e4m3_encode(1000.0), 0x7E);
    assert_eq!(formats::e4m3_encode(-1000.0), 0xFE);
    assert_eq!(formats::e4m3_encode(f32::INFINITY), 0x7E);
    assert_eq!(formats::e4m3_encode(f32::NAN), 0x7F);
}

#[test]
fn ue8m0_decode_endpoints() {
    assert_eq!(formats::ue8m0_decode(127), 1.0);
    assert_eq!(formats::ue8m0_decode(128), 2.0);
    assert_eq!(formats::ue8m0_decode(126), 0.5);
    assert_eq!(formats::ue8m0_decode(0), f32::from_bits(0x0040_0000));
    assert_eq!(formats::ue8m0_decode(1), f32::MIN_POSITIVE);
    assert_eq!(formats::ue8m0_decode(254), 2.0_f32.powi(127));
    assert!(formats::ue8m0_decode(255).is_nan());
}

#[test]
fn e2m1_table_and_nibble_order() {
    let expected = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    for (nibble, value) in expected.iter().enumerate() {
        assert_eq!(formats::e2m1_decode(nibble as u8), *value);
    }
    // convert.py: low nibble is the first (even) element, high nibble the second.
    assert_eq!(formats::fp4_unpack(0x21), [0.5, 1.0]);
    assert_eq!(formats::fp4_unpack(0x9F), [-6.0, -0.5]);
}

#[test]
fn bf16_round_to_nearest_even_including_ties() {
    assert_eq!(formats::bf16_round(1.0), 1.0);
    // 1 + 2^-8 is the midpoint of 1.0 (even) and 1 + 2^-7: ties to 1.0.
    assert_eq!(formats::bf16_round(1.0 + 2.0_f32.powi(-8)), 1.0);
    // 1 + 3*2^-8 is the midpoint of 1 + 2^-7 (odd) and 1 + 2^-6 (even).
    assert_eq!(
        formats::bf16_round(1.0 + 3.0 * 2.0_f32.powi(-8)),
        1.0 + 2.0_f32.powi(-6)
    );
    // Just above the first midpoint rounds up.
    assert_eq!(
        formats::bf16_round(1.0 + 2.0_f32.powi(-8) + 2.0_f32.powi(-20)),
        1.0 + 2.0_f32.powi(-7)
    );
    assert_eq!(formats::bf16_round(-1.0 - 2.0_f32.powi(-8)), -1.0);
    assert!(formats::bf16_round(f32::NAN).is_nan());
    assert_eq!(formats::bf16_round(f32::MAX), f32::INFINITY);
    assert_eq!(formats::bf16_to_f32(0x3F80), 1.0);
    assert_eq!(formats::bf16_to_f32(0xC000), -2.0);
    assert_eq!(formats::f32_to_bf16_bits(-2.0), 0xC000);
}

#[test]
fn fast_round_scale_is_a_power_of_two_ceiling() {
    // 100 / 448 = 0.2232 -> ceil(log2) = -2 -> 0.25
    assert_eq!(formats::fast_round_scale(100.0), 0.25);
    // 3 / 448 = 0.00670 -> ceil(log2) = -7
    assert_eq!(formats::fast_round_scale(3.0), 2.0_f32.powi(-7));
    // Exact power-of-two quotient keeps its exponent (mantissa bits zero).
    assert_eq!(formats::fast_round_scale(448.0 * 0.5), 0.5);
    assert_eq!(formats::fast_round_scale(448.0 * 4.0), 4.0);
}

#[test]
fn act_quant_literal_vectors() {
    // Block with amax 100: scale 0.25; 100 / 0.25 = 400 is the exact midpoint of
    // 384 and 416 -> ties-to-even picks 384; 1.0 / 0.25 = 4 exact.
    let mut x = vec![0.0_f32; 256];
    x[0] = 100.0;
    x[1] = 1.0;
    x[2] = -100.0;
    // Second block: all zero -> amax floor 1e-4 -> scale 2^-22.
    let q = formats::act_quant(&x, 128);
    assert_eq!(q.scales.len(), 2);
    assert_eq!(q.scales[0], 0.25);
    assert_eq!(q.scales[1], 2.0_f32.powi(-22));
    assert_eq!(q.values[0], 384.0);
    assert_eq!(q.values[1], 4.0);
    assert_eq!(q.values[2], -384.0);
    assert!(q.values[128..].iter().all(|v| *v == 0.0));

    // Amax floor: a tiny single value in a block is quantised against the
    // floored amax (1e-4), not against itself.
    let mut tiny = vec![0.0_f32; 128];
    tiny[0] = 1e-4;
    let q = formats::act_quant(&tiny, 128);
    assert_eq!(q.scales[0], 2.0_f32.powi(-22));
    // 1e-4 / 2^-22 = 419.43 -> nearest e4m3 is 416.
    assert_eq!(q.values[0], 416.0);

    // Every quantised value is clamped into +-448.
    let mut big = vec![0.0_f32; 128];
    big[0] = 1.0e30;
    big[1] = -1.0e30;
    let q = formats::act_quant(&big, 128);
    assert!(q.values.iter().all(|v| v.abs() <= 448.0));
}

#[test]
fn kv_fake_quant_block_64_literal_vectors() {
    let mut x = vec![0.0_f32; 128];
    // Block 0: amax 3.0 -> scale 2^-7.
    x[0] = 3.0;
    x[1] = 1.0;
    x[2] = 0.1;
    formats::fake_quant_fp8(&mut x, 64);
    assert_eq!(x[0], 3.0);
    assert_eq!(x[1], 1.0);
    // 0.1 / 2^-7 = 12.8 -> 13 -> 13 * 2^-7 = 0.1015625 (exact in bf16).
    assert_eq!(x[2], 0.1015625);
    assert!(x[64..].iter().all(|v| *v == 0.0));
}

#[test]
fn sinkhorn_matches_hand_computed_matrices() {
    let ln3 = 3.0_f32.ln();
    // hc = 2: mixes = [pre0, pre1, post0, post1, comb(2x2)], scale = 1, base = 0.
    // Doubly stochastic logits: rows softmax to [.25,.75] and [.75,.25].
    let mixes = [0.0, 0.0, 0.0, 0.0, 0.0, ln3, ln3, 0.0];
    let coeffs = ops::hc_split_sinkhorn(&mixes, &[1.0, 1.0, 1.0], &[0.0; 8], 2, 2, 0.0);
    assert_close(&coeffs.comb, &[0.25, 0.75, 0.75, 0.25], 1e-6);
    assert_close(&coeffs.pre, &[0.5, 0.5], 1e-6);
    assert_close(&coeffs.post, &[1.0, 1.0], 1e-6);

    // Row 0 softmax [.25,.75], row 1 uniform; hand-iterated twice with eps = 0:
    //   column normalise -> [[1/3, .6], [2/3, .4]]
    //   row normalise, column normalise -> [[4/11, 12/19], [7/11, 7/19]]
    let mixes = [0.0, 0.0, 0.0, 0.0, 0.0, ln3, 0.0, 0.0];
    let coeffs = ops::hc_split_sinkhorn(&mixes, &[1.0, 1.0, 1.0], &[0.0; 8], 2, 2, 0.0);
    assert_close(
        &coeffs.comb,
        &[4.0 / 11.0, 12.0 / 19.0, 7.0 / 11.0, 7.0 / 19.0],
        1e-5,
    );
    let coeffs = ops::hc_split_sinkhorn(&mixes, &[1.0, 1.0, 1.0], &[0.0; 8], 2, 1, 0.0);
    assert_close(&coeffs.comb, &[1.0 / 3.0, 0.6, 2.0 / 3.0, 0.4], 1e-6);
}

#[test]
fn sinkhorn_uses_scale_base_and_eps_per_kernel_split() {
    let mixes = [1.0, -1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let base = [0.5, 0.0, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0];
    let eps = 1e-3_f32;
    let coeffs = ops::hc_split_sinkhorn(&mixes, &[2.0, 3.0, 1.0], &base, 2, 20, eps);
    let sigmoid = |v: f64| 1.0 / (1.0 + (-v).exp());
    let expected_pre = [
        (sigmoid(1.0 * 2.0 + 0.5) + f64::from(eps)) as f32,
        (sigmoid(-2.0) + f64::from(eps)) as f32,
    ];
    let expected_post = [
        (2.0 * sigmoid(2.0 * 3.0 + 0.25)) as f32,
        (2.0 * sigmoid(0.0)) as f32,
    ];
    assert_close(&coeffs.pre, &expected_pre, 1e-6);
    assert_close(&coeffs.post, &expected_post, 1e-6);
    // 20 iterations of eps-regularised Sinkhorn: nearly doubly stochastic.
    let rows = [
        coeffs.comb[0] + coeffs.comb[1],
        coeffs.comb[2] + coeffs.comb[3],
    ];
    let cols = [
        coeffs.comb[0] + coeffs.comb[2],
        coeffs.comb[1] + coeffs.comb[3],
    ];
    for sum in rows.iter().chain(cols.iter()) {
        assert!(close(*sum, 1.0, 5e-3), "sum {sum}");
    }
}

#[test]
fn hc_post_combines_post_and_comb_per_model_py() {
    let x = [10.0, 20.0];
    let residual = [1.0, 2.0, 3.0, 4.0]; // two streams, d = 2
    let post = [0.5, 2.0];
    let comb = [1.0, 0.0, 0.25, 0.5]; // comb[j][k]
    let y = ops::hc_post(&x, &residual, &post, &comb, 2, NumericsMode::F32);
    // k=0: 0.5*x + comb[0][0]*r0 + comb[1][0]*r1
    // k=1: 2.0*x + comb[0][1]*r0 + comb[1][1]*r1
    assert_close(
        &y,
        &[
            0.5 * 10.0 + 1.0 * 1.0 + 0.25 * 3.0,
            0.5 * 20.0 + 1.0 * 2.0 + 0.25 * 4.0,
            2.0 * 10.0 + 0.0 * 1.0 + 0.5 * 3.0,
            2.0 * 20.0 + 0.0 * 2.0 + 0.5 * 4.0,
        ],
        1e-6,
    );
}

#[test]
fn sink_attention_single_key_matches_kernel_formula() {
    // kernel.py:sparse_attn_kernel with one valid key:
    //   s = (q . kv) * scale ; o = kv / (1 + exp(sink - s))  (sink is NOT scaled)
    let q = [1.0_f32, 2.0];
    let kv = [3.0_f32, 4.0];
    let scale = 0.5_f32;
    let sink = 0.25_f32;
    let out = ops::sink_attention_head(&q, &[&kv], sink, scale, NumericsMode::F32);
    let s = f64::from((1.0 * 3.0 + 2.0 * 4.0) * scale);
    let gate = 1.0 / (1.0 + (f64::from(sink) - s).exp());
    assert_close(&out, &[(3.0 * gate) as f32, (4.0 * gate) as f32], 1e-6);
    assert!(close(out[0], 3.0 * 0.99478, 1e-3));
    let kept = ops::sink_attention_head(&q, &[&kv], -1.0e4, scale, NumericsMode::F32);
    assert_close(&kept, &kv, 1e-6);
    let erased = ops::sink_attention_head(&q, &[&kv], 1.0e4, scale, NumericsMode::F32);
    assert!(erased.iter().all(|v| v.abs() < 1e-6));
}

#[test]
fn sink_attention_two_keys_is_a_softmax_with_a_sink_slot() {
    let q = [1.0_f32];
    let k0 = [1.0_f32];
    let k1 = [2.0_f32];
    let out = ops::sink_attention_head(&q, &[&k0, &k1], 0.0, 1.0, NumericsMode::F32);
    let (e0, e1, es) = (1.0_f64.exp(), 2.0_f64.exp(), 1.0_f64);
    let expected = (e0 * 1.0 + e1 * 2.0) / (e0 + e1 + es);
    assert!(close(out[0], expected as f32, 1e-5));
}

#[test]
fn softplus_and_sqrt_softplus_follow_torch_threshold_semantics() {
    assert!(close(ops::softplus(0.0), 2.0_f32.ln(), 1e-6));
    assert!(close(ops::sqrt_softplus(0.0), 2.0_f32.ln().sqrt(), 1e-6));
    // threshold = 20: strictly above returns x unchanged.
    assert_eq!(ops::softplus(25.0), 25.0);
    assert!(close(ops::sqrt_softplus(25.0), 5.0, 1e-6));
    // At exactly 20 the log1p(exp) branch runs and rounds to 20 in f32.
    assert!(close(ops::softplus(20.0), 20.0, 1e-5));
    let tiny = ops::softplus(-30.0);
    assert!(tiny > 0.0 && tiny < 1e-12);
    assert!(close(ops::softplus(1.0), (1.0_f32.exp() + 1.0).ln(), 1e-6));
}

fn gate(topk: usize, score_func: ScoreFunc) -> ops::GateParams {
    ops::GateParams {
        topk,
        score_func,
        route_scale: 1.5,
    }
}

#[test]
fn routing_tie_break_selects_lower_expert_id() {
    let logits = [0.0, 2.0, 2.0, -1.0, 2.0];
    let routed = ops::route(&logits, None, None, &gate(2, ScoreFunc::Sigmoid));
    match routed {
        Ok(routed) => assert_eq!(routed.ids, vec![1, 2]),
        Err(error) => panic!("routing failed: {error}"),
    }
}

#[test]
fn routing_bias_changes_selection_but_not_weights() {
    // Unbiased sigmoid scores order [0, 1, 2]; the bias lifts expert 1 on top.
    let logits = [1.0_f32, 0.0, 0.5];
    let bias = [0.0_f32, 1.0, 0.0];
    let routed = ops::route(&logits, Some(&bias), None, &gate(2, ScoreFunc::Sigmoid));
    let routed = match routed {
        Ok(routed) => routed,
        Err(error) => panic!("routing failed: {error}"),
    };
    let sigmoid = |v: f32| 1.0 / (1.0 + (-v).exp());
    // biased: e0 = s(1), e1 = s(0)+1 = 1.5, e2 = s(.5): top-2 = [1, 0]
    assert_eq!(routed.ids, vec![1, 0]);
    let (w1, w0) = (sigmoid(0.0), sigmoid(1.0));
    let sum = w1 + w0;
    assert_close(&routed.weights, &[w1 / sum * 1.5, w0 / sum * 1.5], 1e-6);
    assert_close(
        &routed.scores,
        &[sigmoid(1.0), sigmoid(0.0), sigmoid(0.5)],
        1e-6,
    );
}

#[test]
fn routing_softmax_is_not_sum_normalised() {
    let logits = [0.0_f32, 1.0, 2.0];
    let routed = match ops::route(&logits, None, None, &gate(2, ScoreFunc::Softmax)) {
        Ok(routed) => routed,
        Err(error) => panic!("routing failed: {error}"),
    };
    assert_eq!(routed.ids, vec![2, 1]);
    let total: f64 = [0.0_f64, 1.0, 2.0].iter().map(|v| v.exp()).sum();
    let expected = [
        (2.0_f64.exp() / total * 1.5) as f32,
        (1.0_f64.exp() / total * 1.5) as f32,
    ];
    assert_close(&routed.weights, &expected, 1e-6);
}

#[test]
fn routing_forced_ids_for_hash_layers_gather_unbiased_scores() {
    let logits = [0.5_f32, -0.5, 1.0, 2.0];
    let hash_ids = [3_usize, 0];
    let routed = ops::route(
        &logits,
        None,
        Some(&hash_ids),
        &gate(2, ScoreFunc::SqrtSoftplus),
    );
    let routed = match routed {
        Ok(routed) => routed,
        Err(error) => panic!("routing failed: {error}"),
    };
    assert_eq!(routed.ids, vec![3, 0]);
    let s3 = ops::sqrt_softplus(2.0);
    let s0 = ops::sqrt_softplus(0.5);
    let sum = s3 + s0;
    assert_close(&routed.weights, &[s3 / sum * 1.5, s0 / sum * 1.5], 1e-6);
    // Out-of-range or duplicate ids are typed errors.
    assert!(matches!(
        ops::route(&logits, None, Some(&[4, 0]), &gate(2, ScoreFunc::Sigmoid)),
        Err(OracleError::InvalidRouting { .. })
    ));
    assert!(matches!(
        ops::route(&logits, None, Some(&[1, 1]), &gate(2, ScoreFunc::Sigmoid)),
        Err(OracleError::InvalidRouting { .. })
    ));
    assert!(matches!(
        ops::route(&logits, None, Some(&[1]), &gate(2, ScoreFunc::Sigmoid)),
        Err(OracleError::InvalidRouting { .. })
    ));
}

#[test]
fn swiglu_clamps_gate_above_and_up_symmetrically() {
    let silu = |x: f64| x / (1.0 + (-x).exp());
    // limit 10: gate 20 -> 10 (upper only), up -50 -> -10.
    let out = ops::swiglu(20.0, -50.0, 10.0);
    assert!(close(out, (silu(10.0) * -10.0) as f32, 1e-3));
    let out = ops::swiglu(-20.0, 3.0, 10.0);
    assert!(close(out, (silu(-20.0) * 3.0) as f32, 1e-6));
    // limit 0 disables clamping entirely (model.py:600 `swiglu_limit > 0`).
    let out = ops::swiglu(20.0, -50.0, 0.0);
    assert!(close(out, (silu(20.0) * -50.0) as f32, 1e-3));
}

#[test]
fn rms_norm_f32_and_qat_rounding() {
    let x = [3.0_f32, 4.0];
    let weight = [1.0_f32, 2.0];
    let eps = 0.0;
    let out = ops::rms_norm(&x, &weight, eps, NumericsMode::F32);
    let r = 1.0 / (12.5_f32).sqrt();
    assert_close(&out, &[3.0 * r, 4.0 * r * 2.0], 1e-6);
    let qat = ops::rms_norm(&x, &weight, eps, NumericsMode::UpstreamQat);
    for (value, exact) in qat.iter().zip(out.iter()) {
        assert_eq!(*value, formats::bf16_round(*exact));
    }
}

#[test]
fn rope_is_identity_at_position_zero_and_rotates_otherwise() {
    let freqs = ops::rope_inv_freqs(4, 0, 10000.0, 40.0, 32.0, 1.0);
    assert_close(&freqs, &[1.0, 0.01], 1e-6);
    let mut x = [1.0_f32, 0.0, 1.0, 0.0];
    ops::apply_rope(&mut x, &freqs, 0, false, NumericsMode::F32);
    assert_eq!(x, [1.0, 0.0, 1.0, 0.0]);
    let mut y = [1.0_f32, 0.0, 1.0, 0.0];
    ops::apply_rope(&mut y, &freqs, 1, false, NumericsMode::F32);
    assert_close(
        &y,
        &[
            1.0_f64.cos() as f32,
            1.0_f64.sin() as f32,
            0.01_f64.cos() as f32,
            0.01_f64.sin() as f32,
        ],
        1e-6,
    );
    ops::apply_rope(&mut y, &freqs, 1, true, NumericsMode::F32);
    assert_close(&y, &[1.0, 0.0, 1.0, 0.0], 1e-6);
}

#[test]
fn yarn_rope_interpolates_low_frequencies_only() {
    // original_seq_len > 0 enables YaRN (model.py:221). For dim 64, base 10000,
    // original_seq_len 65536, betas 32 / 1: low = floor(20.1) = 20 and
    // high = ceil(32.1) = 33, so pairs 0..=20 keep their frequency and the
    // ramp (i - 20) / 13 blends toward freq / factor beyond that.
    let plain = ops::rope_inv_freqs(64, 0, 10000.0, 16.0, 32.0, 1.0);
    let yarn = ops::rope_inv_freqs(64, 65536, 10000.0, 16.0, 32.0, 1.0);
    assert_eq!(plain.len(), 32);
    assert_eq!(yarn.len(), 32);
    for i in 0..=20 {
        assert_eq!(yarn[i], plain[i], "pair {i}");
    }
    for i in [21_usize, 25, 31] {
        let ramp = (i as f64 - 20.0) / 13.0;
        let f = f64::from(plain[i]);
        let expected = f / 16.0 * ramp + f * (1.0 - ramp);
        assert!(
            (f64::from(yarn[i]) - expected).abs() < expected * 1e-5,
            "pair {i}: {} vs {expected}",
            yarn[i]
        );
    }
}

#[test]
fn compressed_attention_adds_no_keys_at_position_zero() {
    for ratio in [4_usize, 128] {
        assert!(!ops::compressor_should_compress(1, ratio));
        let plan = ops::key_plan(128, ratio, 1, 512);
        assert_eq!(plan.window_keys, 1);
        assert_eq!(plan.compressed_keys, 0);
    }
    let plan = ops::key_plan(128, 0, 1, 512);
    assert_eq!((plan.window_keys, plan.compressed_keys), (1, 0));
    assert!(ops::compressor_should_compress(8, 4));
    assert_eq!(ops::key_plan(128, 4, 8, 512).compressed_keys, 2);
    assert_eq!(ops::key_plan(128, 128, 256, 512).compressed_keys, 2);
}

fn bytes_f32(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[test]
fn safetensors_parser_reads_header_and_byte_ranges() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("tiny.safetensors");
    let specs = vec![
        TensorSpec::new("a", "F32", vec![2, 2], bytes_f32(&[1.0, 2.0, 3.0, 4.0])),
        TensorSpec::new(
            "b",
            "BF16",
            vec![3],
            vec![0x80, 0x3F, 0x00, 0x40, 0x40, 0x40],
        ),
        TensorSpec::new("c", "I8", vec![4], vec![1, 2, 3, 4]),
    ];
    write_safetensors(&path, &specs).expect("write");
    let header = ShardHeader::read(&path).expect("header");
    let a = header.tensors.get("a").expect("tensor a");
    assert_eq!((a.dtype.as_str(), a.shape.clone()), ("F32", vec![2, 2]));
    assert_eq!(a.end - a.start, 16);
    let b = header.tensors.get("b").expect("tensor b");
    assert_eq!(b.end - b.start, 6);
    assert_eq!(header.tensors.len(), 3);

    let index = serde_json::json!({
        "metadata": {"total_size": 26},
        "weight_map": {"a": "tiny.safetensors", "b": "tiny.safetensors", "c": "tiny.safetensors"}
    });
    std::fs::write(
        dir.path().join("model.safetensors.index.json"),
        index.to_string(),
    )
    .expect("write index");
    let checkpoint = Checkpoint::open(dir.path()).expect("open");
    let tail = checkpoint.read("a", 8, 8).expect("range");
    assert_eq!(tail, bytes_f32(&[3.0, 4.0]));
    assert_eq!(checkpoint.read_all("c").expect("c"), vec![1, 2, 3, 4]);
    assert!(checkpoint.expect("a", &["F32"], &[2, 2]).is_ok());
    assert!(matches!(
        checkpoint.expect("a", &["BF16"], &[2, 2]),
        Err(OracleError::DtypeMismatch { .. })
    ));
    assert!(matches!(
        checkpoint.expect("a", &["F32"], &[4]),
        Err(OracleError::ShapeMismatch { .. })
    ));
    assert!(matches!(
        checkpoint.read("a", 12, 8),
        Err(OracleError::TensorOutOfBounds { .. })
    ));
    assert!(matches!(
        checkpoint.read_all("zzz"),
        Err(OracleError::TensorNotInIndex { .. })
    ));
}

#[test]
fn safetensors_header_rejects_truncated_and_oversized_headers() {
    let dir = tempfile::tempdir().expect("tempdir");
    let short = dir.path().join("short.safetensors");
    std::fs::write(&short, [1_u8, 2, 3]).expect("write");
    assert!(ShardHeader::read(&short).is_err());
    let huge = dir.path().join("huge.safetensors");
    let mut data = u64::MAX.to_le_bytes().to_vec();
    data.extend_from_slice(b"{}");
    std::fs::write(&huge, data).expect("write");
    assert!(matches!(
        ShardHeader::read(&huge),
        Err(OracleError::MalformedHeader { .. })
    ));
}

#[test]
fn errors_never_display_a_filesystem_path() {
    let dir = tempfile::tempdir().expect("tempdir");
    let missing = dir.path().join("secret_checkpoint_dir_name");
    let error = match Checkpoint::open(&missing) {
        Ok(_) => panic!("opening a missing root must fail"),
        Err(error) => error,
    };
    let text = format!("{error} / {error:?}");
    assert!(!text.contains("secret_checkpoint_dir_name"), "{text}");
    assert!(!text.contains('/') || !text.contains("tmp"), "{text}");
    assert!(!text.contains(".safetensors"), "{text}");
}

fn lookup<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
    move |key| {
        pairs
            .iter()
            .find(|(k, _)| *k == key)
            .map(|(_, v)| (*v).to_owned())
    }
}

#[test]
fn settings_require_root_and_apply_documented_defaults() {
    match OracleSettings::from_lookup(&lookup(&[])) {
        Err(OracleError::MissingEnv { var }) => assert_eq!(var, "ATLAS_DEEPSEEK_V4_ROOT"),
        other => panic!("expected MissingEnv, got {other:?}"),
    }
    let message = format!(
        "{}",
        OracleSettings::from_lookup(&lookup(&[])).expect_err("must fail")
    );
    assert!(
        !message.contains('/') && !message.contains("models"),
        "{message}"
    );

    let settings =
        OracleSettings::from_lookup(&lookup(&[("ATLAS_DEEPSEEK_V4_ROOT", "r")])).expect("settings");
    assert_eq!(settings.numerics, NumericsMode::F32);
    assert_eq!(settings.token, 0);
    assert_eq!(settings.layers, None);
    assert!(settings.pin_routing.is_empty());
    assert!(settings.dump_dir.is_none());
}

#[test]
fn settings_parse_numerics_token_layers_pins_and_dump_dir() {
    let settings = OracleSettings::from_lookup(&lookup(&[
        ("ATLAS_DEEPSEEK_V4_ROOT", "r"),
        ("ATLAS_ORACLE_NUMERICS", "upstream-qat"),
        ("ATLAS_ORACLE_TOKEN", "77"),
        ("ATLAS_ORACLE_LAYERS", "5"),
        (
            "ATLAS_ORACLE_PIN_ROUTING",
            r#"{"3":[1,2,3,4,5,6],"0":[9,8,7,6,5,4]}"#,
        ),
        ("ATLAS_ORACLE_DUMP_DIR", "d"),
    ]))
    .expect("settings");
    assert_eq!(settings.numerics, NumericsMode::UpstreamQat);
    assert_eq!(settings.token, 77);
    assert_eq!(settings.layers, Some(5));
    assert_eq!(settings.pin_routing.get(&3), Some(&vec![1, 2, 3, 4, 5, 6]));
    assert_eq!(settings.pin_routing.get(&0), Some(&vec![9, 8, 7, 6, 5, 4]));
    assert!(settings.dump_dir.is_some());

    for (var, value) in [
        ("ATLAS_ORACLE_NUMERICS", "fp16"),
        ("ATLAS_ORACLE_TOKEN", "-1"),
        ("ATLAS_ORACLE_LAYERS", "0"),
        ("ATLAS_ORACLE_PIN_ROUTING", "not json"),
        ("ATLAS_ORACLE_PIN_ROUTING", r#"{"x":[1]}"#),
    ] {
        let result =
            OracleSettings::from_lookup(&lookup(&[("ATLAS_DEEPSEEK_V4_ROOT", "r"), (var, value)]));
        assert!(
            matches!(result, Err(OracleError::InvalidEnv { .. })),
            "{var}={value}: {result:?}"
        );
    }
}

#[test]
fn model_args_apply_model_py_defaults_and_reject_unknown_keys() {
    let args = ModelArgs::from_json_str(r#"{"dim": 256}"#).expect("args");
    assert_eq!(args.dim, 256);
    assert_eq!(args.n_layers, 7);
    assert_eq!(args.hc_mult, 4);
    assert_eq!(args.hc_sinkhorn_iters, 20);
    assert_eq!(args.norm_eps, 1e-6);
    assert_eq!(args.hc_eps, 1e-6);
    assert_eq!(args.compress_ratios, vec![0, 0, 4, 128, 4, 128, 4, 0]);
    assert!(matches!(
        ModelArgs::from_json_str(r#"{"not_a_field": 1}"#),
        Err(OracleError::InvalidConfig { .. })
    ));
}

#[test]
fn stage_summary_statistics_and_fnv1a_hash() {
    // FNV-1a 64 of the empty input is the offset basis.
    assert_eq!(summary::fnv1a64(&[]), 0xcbf2_9ce4_8422_2325);
    // One f32 0.0 = four zero bytes: hand-iterated FNV-1a.
    let mut expected = 0xcbf2_9ce4_8422_2325_u64;
    for _ in 0..4 {
        expected ^= 0;
        expected = expected.wrapping_mul(0x0000_0100_0000_01b3);
    }
    assert_eq!(summary::fnv1a64(&[0.0]), expected);
    assert_ne!(summary::fnv1a64(&[1.0]), summary::fnv1a64(&[2.0]));

    let stage = Stage {
        name: "demo".to_owned(),
        value: StageValue::Tensor {
            shape: vec![2, 3],
            values: vec![3.0, -4.0, 0.0, 0.0, 0.0, 0.0],
        },
    };
    let summary = summary::summarize(&stage);
    assert_eq!(summary.shape, vec![2, 3]);
    assert!((summary.l2 - 5.0).abs() < 1e-12);
    assert!((summary.mean - (-1.0 / 6.0)).abs() < 1e-12);
    assert_eq!(summary.max_abs, 4.0);
    assert_eq!(summary.first, vec![3.0, -4.0, 0.0, 0.0]);
    let table = summary::format_table(&[summary]);
    assert!(table.contains("demo"));
    assert!(table.contains("2x3"));
}

fn synthetic_checkpoint(dir: &std::path::Path, mutate: &dyn Fn(&mut Vec<TensorSpec>)) -> ModelArgs {
    let config = synthetic::tiny_config_json();
    let args = ModelArgs::from_json_str(&config.to_string()).expect("tiny args");
    let mut tensors = synthetic::tiny_tensors(&args, 0x5EED);
    mutate(&mut tensors);
    synthetic::write_checkpoint(dir, &config, &tensors, 2).expect("write checkpoint");
    args
}

fn options(numerics: NumericsMode) -> ForwardOptions {
    ForwardOptions {
        token: 3,
        position: 0,
        layers: 3,
        numerics,
        pin_routing: BTreeMap::new(),
    }
}

fn run(dir: &std::path::Path, args: &ModelArgs, options: &ForwardOptions) -> ForwardOutput {
    let checkpoint = Checkpoint::open(dir).expect("open synthetic checkpoint");
    match model::forward(&checkpoint, args, options) {
        Ok(output) => output,
        Err(error) => panic!("synthetic forward failed: {error}"),
    }
}

fn l2(values: &[f32]) -> f64 {
    values
        .iter()
        .map(|v| f64::from(*v) * f64::from(*v))
        .sum::<f64>()
        .sqrt()
}

fn tensor_values<'a>(output: &'a ForwardOutput, name: &str) -> &'a [f32] {
    match output.stage(name) {
        Some(Stage {
            value: StageValue::Tensor { values, .. },
            ..
        }) => values,
        other => panic!(
            "stage {name} missing or not a tensor: {:?}",
            other.map(|s| &s.name)
        ),
    }
}

#[test]
fn synthetic_end_to_end_is_deterministic_and_emits_every_stage() {
    let dir = tempfile::tempdir().expect("tempdir");
    let args = synthetic_checkpoint(dir.path(), &|_| {});
    let first = run(dir.path(), &args, &options(NumericsMode::F32));
    let second = run(dir.path(), &args, &options(NumericsMode::F32));
    assert_eq!(first.logits, second.logits);
    assert_eq!(first.selected_token, second.selected_token);
    assert!(first.logits.iter().all(|v| v.is_finite()));
    assert_eq!(first.logits.len(), args.vocab_size);

    let mut expected = vec!["embed".to_owned()];
    for layer in 0..3 {
        for stage in [
            "hc_attn_pre",
            "attn_norm",
            "attn_q",
            "attn_kv",
            "attn_out",
            "hc_attn_post",
            "hc_ffn_pre",
            "ffn_norm",
            "routing",
            "shared",
            "ffn_out",
            "hc_ffn_post",
        ] {
            expected.push(format!("layer_{layer}_{stage}"));
        }
    }
    for stage in ["hc_head", "final_norm", "logits", "selected_token"] {
        expected.push(stage.to_owned());
    }
    let names: Vec<&str> = first.stages.iter().map(|s| s.name.as_str()).collect();
    assert_eq!(names, expected);

    let mut best = 0_usize;
    for (id, value) in first.logits.iter().enumerate() {
        if *value > first.logits[best] {
            best = id;
        }
    }
    assert_eq!(first.selected_token as usize, best);

    for layer in 0..3 {
        let ids = first.routing_ids(layer).expect("routing ids");
        assert_eq!(ids.len(), args.n_activated_experts);
        let mut sorted = ids.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), ids.len());
    }

    let summaries: Vec<_> = first.stages.iter().map(summary::summarize).collect();
    assert_eq!(summaries.len(), first.stages.len());
    let embed = tensor_values(&first, "embed");
    assert_eq!(
        summaries[0].hash,
        summary::fnv1a64(embed),
        "embed summary hash"
    );
}

#[test]
fn synthetic_upstream_qat_differs_from_f32_but_stays_close() {
    let dir = tempfile::tempdir().expect("tempdir");
    let args = synthetic_checkpoint(dir.path(), &|_| {});
    let f32_run = run(dir.path(), &args, &options(NumericsMode::F32));
    let qat_run = run(dir.path(), &args, &options(NumericsMode::UpstreamQat));
    let qat_again = run(dir.path(), &args, &options(NumericsMode::UpstreamQat));
    assert_eq!(qat_run.logits, qat_again.logits, "QAT is deterministic");
    assert_ne!(
        f32_run.logits, qat_run.logits,
        "QAT rounding must change logits"
    );
    assert_eq!(
        tensor_values(&f32_run, "embed"),
        tensor_values(&qat_run, "embed")
    );
    // The first mHC mix is computed from identical inputs in both modes up to
    // the BF16 rounding of the pre-mix output.
    let a = tensor_values(&f32_run, "layer_0_hc_attn_pre");
    let b = tensor_values(&qat_run, "layer_0_hc_attn_pre");
    for (x, y) in a.iter().zip(b.iter()) {
        assert_eq!(*y, formats::bf16_round(*x));
    }
    // Free routing can legitimately flip an expert between the modes (the
    // discrete top-k amplifies activation noise), so the closeness check pins
    // both runs to the F32 run's routing, as the real-checkpoint comparisons do.
    let mut pinned = BTreeMap::new();
    for layer in 0..3 {
        pinned.insert(layer, f32_run.routing_ids(layer).expect("ids").to_vec());
    }
    let mut f32_pinned = options(NumericsMode::F32);
    f32_pinned.pin_routing = pinned.clone();
    let mut qat_pinned = options(NumericsMode::UpstreamQat);
    qat_pinned.pin_routing = pinned;
    let fa_run = run(dir.path(), &args, &f32_pinned);
    let fb_run = run(dir.path(), &args, &qat_pinned);
    assert_eq!(
        fa_run.logits, f32_run.logits,
        "pinning to own routing is a no-op"
    );
    // Relative L2 difference of the final normalised state stays small
    // (BF16/FP8 activation noise only: ~5-13% per stage on random weights).
    let fa = tensor_values(&fa_run, "final_norm");
    let fb = tensor_values(&fb_run, "final_norm");
    let diff: Vec<f32> = fa.iter().zip(fb.iter()).map(|(x, y)| x - y).collect();
    let rel = l2(&diff) / l2(fa);
    assert!(rel > 0.0, "modes must differ");
    assert!(rel < 0.3, "relative L2 difference too large: {rel}");
}

#[test]
fn synthetic_pinned_routing_forces_ids_and_keeps_scores() {
    let dir = tempfile::tempdir().expect("tempdir");
    let args = synthetic_checkpoint(dir.path(), &|_| {});
    let free = run(dir.path(), &args, &options(NumericsMode::F32));
    let free_ids = free.routing_ids(1).expect("ids").to_vec();
    let mut pinned: Vec<usize> = (0..args.n_routed_experts).rev().take(2).collect();
    if pinned == free_ids {
        pinned = vec![0, 1];
    }
    let mut pinned_options = options(NumericsMode::F32);
    pinned_options.pin_routing.insert(1, pinned.clone());
    let forced = run(dir.path(), &args, &pinned_options);
    assert_eq!(forced.routing_ids(1).expect("ids"), pinned.as_slice());
    assert_eq!(
        forced.routing_scores(1).expect("scores"),
        free.routing_scores(1).expect("scores")
    );
    assert_eq!(
        tensor_values(&free, "layer_0_hc_ffn_post"),
        tensor_values(&forced, "layer_0_hc_ffn_post")
    );
    let mut bad = options(NumericsMode::F32);
    bad.pin_routing.insert(1, vec![0, 0]);
    let checkpoint = Checkpoint::open(dir.path()).expect("open");
    assert!(matches!(
        model::forward(&checkpoint, &args, &bad),
        Err(OracleError::InvalidRouting { .. })
    ));
}

#[test]
fn synthetic_layer_prefix_runs_head_on_a_partial_stack() {
    let dir = tempfile::tempdir().expect("tempdir");
    let args = synthetic_checkpoint(dir.path(), &|_| {});
    let mut one = options(NumericsMode::F32);
    one.layers = 1;
    let output = run(dir.path(), &args, &one);
    assert!(output.stage("layer_0_ffn_out").is_some());
    assert!(output.stage("layer_1_ffn_out").is_none());
    assert!(output.stage("logits").is_some());
}

#[test]
fn forward_refuses_nonzero_position_bad_token_and_bad_layer_count() {
    let dir = tempfile::tempdir().expect("tempdir");
    let args = synthetic_checkpoint(dir.path(), &|_| {});
    let checkpoint = Checkpoint::open(dir.path()).expect("open");
    let mut later = options(NumericsMode::F32);
    later.position = 1;
    assert!(matches!(
        model::forward(&checkpoint, &args, &later),
        Err(OracleError::UnsupportedPosition { position: 1 })
    ));
    let mut bad_token = options(NumericsMode::F32);
    bad_token.token = args.vocab_size as u32;
    assert!(matches!(
        model::forward(&checkpoint, &args, &bad_token),
        Err(OracleError::InvalidToken { .. })
    ));
    let mut bad_layers = options(NumericsMode::F32);
    bad_layers.layers = args.n_layers + 1;
    assert!(matches!(
        model::forward(&checkpoint, &args, &bad_layers),
        Err(OracleError::InvalidConfig { .. })
    ));
}

#[test]
fn compressor_and_indexer_geometry_is_checked_even_though_unused() {
    let dir = tempfile::tempdir().expect("tempdir");
    let config = synthetic::tiny_config_json();
    let args = ModelArgs::from_json_str(&config.to_string()).expect("args");
    let mut tensors = synthetic::tiny_tensors(&args, 1);
    // Layer 1 has compress ratio 4: corrupt its indexer compressor geometry.
    let target = "layers.1.attn.indexer.compressor.wkv.weight";
    let mut found = false;
    for spec in tensors.iter_mut() {
        if spec.name == target {
            spec.shape = vec![spec.shape[0] + 1, spec.shape[1]];
            spec.bytes.extend(vec![0_u8; spec.shape[1] * 2]);
            found = true;
        }
    }
    assert!(found, "synthetic checkpoint must contain {target}");
    synthetic::write_checkpoint(dir.path(), &config, &tensors, 2).expect("write");
    let checkpoint = Checkpoint::open(dir.path()).expect("open");
    match model::forward(&checkpoint, &args, &options(NumericsMode::F32)) {
        Err(OracleError::ShapeMismatch { name, .. }) => assert_eq!(name, target),
        other => panic!("expected ShapeMismatch, got {:?}", other.map(|_| ())),
    }
}

#[test]
fn dump_writes_bin_files_and_manifest_and_refuses_repo_dirs() {
    let dir = tempfile::tempdir().expect("tempdir");
    let args = synthetic_checkpoint(dir.path(), &|_| {});
    let output = run(dir.path(), &args, &options(NumericsMode::F32));
    let dump = tempfile::tempdir().expect("dump tempdir");
    summary::dump(dump.path(), &output).expect("dump");
    let manifest = std::fs::read_to_string(dump.path().join("manifest.json")).expect("manifest");
    let value: serde_json::Value = serde_json::from_str(&manifest).expect("json");
    let stages = value["stages"].as_array().expect("stages array");
    assert_eq!(stages.len(), output.stages.len());
    let embed_bin = std::fs::read(dump.path().join("embed.bin")).expect("embed.bin");
    assert_eq!(embed_bin, bytes_f32(tensor_values(&output, "embed")));
    assert!(!manifest.contains(".safetensors"));

    // A directory inside a git work tree is refused.
    let repo_like = tempfile::tempdir().expect("repo-like");
    std::fs::create_dir(repo_like.path().join(".git")).expect("mkdir .git");
    let inside = repo_like.path().join("dumps");
    assert!(matches!(
        summary::dump(&inside, &output),
        Err(OracleError::DumpDirInsideRepository)
    ));
}

fn real_settings() -> OracleSettings {
    match OracleSettings::from_lookup(&|key| std::env::var(key).ok()) {
        Ok(settings) => settings,
        Err(error) => panic!("oracle configuration error: {error}"),
    }
}

fn real_forward(settings: &OracleSettings, numerics: NumericsMode) -> (ModelArgs, ForwardOutput) {
    let checkpoint = match Checkpoint::open(&settings.root) {
        Ok(checkpoint) => checkpoint,
        Err(error) => panic!("cannot open checkpoint: {error}"),
    };
    let args = match model::load_model_args(&checkpoint) {
        Ok(args) => args,
        Err(error) => panic!("cannot read model config: {error}"),
    };
    let layers = settings.layers.unwrap_or(args.n_layers);
    let options = ForwardOptions {
        token: settings.token,
        position: 0,
        layers,
        numerics,
        pin_routing: settings.pin_routing.clone(),
    };
    let output = match model::forward(&checkpoint, &args, &options) {
        Ok(output) => output,
        Err(error) => panic!("oracle forward failed: {error}"),
    };
    (args, output)
}

fn print_run(
    args: &ModelArgs,
    settings: &OracleSettings,
    numerics: NumericsMode,
    output: &ForwardOutput,
    layers: usize,
    seconds: f64,
) {
    println!(
        "oracle numerics={numerics:?} token={} layers={layers}/{} wall={seconds:.1}s",
        settings.token, args.n_layers
    );
    if layers < args.n_layers {
        println!("NOTE: partial layer stack; logits and selected token are diagnostic-only");
    }
    let summaries: Vec<_> = output.stages.iter().map(summary::summarize).collect();
    println!("{}", summary::format_table(&summaries));
    for layer in 0..layers {
        if let (Some(ids), Some(weights)) =
            (output.routing_ids(layer), output.routing_weights(layer))
        {
            println!("routing layer {layer}: ids={ids:?} weights={weights:?}");
        }
    }
    println!("selected_token={}", output.selected_token);
    println!("top5_logits={:?}", output.top_logits(5));
    if let Some(dump_dir) = &settings.dump_dir {
        match summary::dump(dump_dir, output) {
            Ok(()) => println!("dump written"),
            Err(error) => panic!("dump failed: {error}"),
        }
    }
}

#[test]
#[ignore = "requires ATLAS_DEEPSEEK_V4_ROOT pointing at the local DeepSeek-V4-Flash checkpoint"]
fn real_checkpoint_position_zero_oracle() {
    let settings = real_settings();
    let started = std::time::Instant::now();
    let (args, output) = real_forward(&settings, settings.numerics);
    let layers = settings.layers.unwrap_or(args.n_layers);
    print_run(
        &args,
        &settings,
        settings.numerics,
        &output,
        layers,
        started.elapsed().as_secs_f64(),
    );
    assert!(output.logits.iter().all(|v| v.is_finite()));
}

#[test]
#[ignore = "requires ATLAS_DEEPSEEK_V4_ROOT; runs both numerics modes and compares routing"]
fn real_checkpoint_f32_vs_upstream_qat() {
    let settings = real_settings();
    let started = std::time::Instant::now();
    let (args, f32_output) = real_forward(&settings, NumericsMode::F32);
    let f32_seconds = started.elapsed().as_secs_f64();
    let started = std::time::Instant::now();
    let (_, qat_output) = real_forward(&settings, NumericsMode::UpstreamQat);
    let qat_seconds = started.elapsed().as_secs_f64();
    let layers = settings.layers.unwrap_or(args.n_layers);
    println!(
        "f32 wall={f32_seconds:.1}s qat wall={qat_seconds:.1}s layers={layers}/{}",
        args.n_layers
    );
    println!(
        "f32 selected_token={} top5={:?}",
        f32_output.selected_token,
        f32_output.top_logits(5)
    );
    println!(
        "qat selected_token={} top5={:?}",
        qat_output.selected_token,
        qat_output.top_logits(5)
    );
    let mut differing = Vec::new();
    for layer in 0..layers {
        let mut a = f32_output
            .routing_ids(layer)
            .map(<[usize]>::to_vec)
            .unwrap_or_default();
        let mut b = qat_output
            .routing_ids(layer)
            .map(<[usize]>::to_vec)
            .unwrap_or_default();
        a.sort_unstable();
        b.sort_unstable();
        if a != b {
            differing.push(layer);
        }
    }
    println!(
        "layers whose top-{} routing set differs between modes: {differing:?}",
        args.n_activated_experts
    );
}

#[test]
fn layer0_attn_norm_input_equals_the_full_forward_stage() {
    let dir = tempfile::tempdir().expect("tempdir");
    let args = synthetic_checkpoint(dir.path(), &|_| {});
    let checkpoint = Checkpoint::open(dir.path()).expect("open synthetic checkpoint");
    for numerics in [NumericsMode::F32, NumericsMode::UpstreamQat] {
        let full = run(dir.path(), &args, &options(numerics));
        let direct = model::layer0_attn_norm_input(&checkpoint, &args, 3, numerics)
            .expect("layer 0 attn_norm input");
        assert_eq!(
            bytes_f32(&direct),
            bytes_f32(tensor_values(&full, "layer_0_attn_norm"))
        );
    }
    assert!(matches!(
        model::layer0_attn_norm_input(
            &checkpoint,
            &args,
            args.vocab_size as u32,
            NumericsMode::F32
        ),
        Err(OracleError::InvalidToken { .. })
    ));
}

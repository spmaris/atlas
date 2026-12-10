use super::super::attention::{
    AttentionWeights, KvCache, attention_step, head_attend, kv_head_for, split_q_gate,
};
use super::super::math::{Mat, Precision, Summation};
use super::super::rope::{apply_rope, cos_sin, inv_freqs};
use super::{assert_close, tiny_config};

#[test]
fn rope_rotates_half_pairs_on_the_leading_dims_only() {
    // cos = 0, sin = 1: out[i] = -x[i + 2], out[i + 2] = x[i]; dims 4.. untouched.
    let mut x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    apply_rope(&mut x, &[0.0; 4], &[1.0; 4], Precision::F32);
    assert_eq!(x, [-3.0, -4.0, 1.0, 2.0, 5.0, 6.0, 7.0, 8.0]);
    let mut y = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    apply_rope(&mut y, &[1.0; 4], &[0.0; 4], Precision::F32);
    assert_eq!(y, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
}

#[test]
fn rope_table_repeats_the_frequencies_and_uses_one_position() {
    let inv = inv_freqs(10000.0, 4);
    assert_close(&inv, &[1.0, 0.01], 1e-6);
    let (cos, sin) = cos_sin(&inv, 2, Precision::F32);
    assert_close(
        &cos,
        &[2.0_f32.cos(), 0.02_f32.cos(), 2.0_f32.cos(), 0.02_f32.cos()],
        1e-6,
    );
    assert_close(
        &sin,
        &[2.0_f32.sin(), 0.02_f32.sin(), 2.0_f32.sin(), 0.02_f32.sin()],
        1e-6,
    );
    let (c0, s0) = cos_sin(&inv, 0, Precision::F32);
    assert_eq!((c0, s0), (vec![1.0; 4], vec![0.0; 4]));
}

#[test]
fn gqa_maps_query_heads_to_kv_heads_in_groups() {
    let map: Vec<usize> = (0..16).map(|h| kv_head_for(h, 16, 2)).collect();
    assert_eq!(map[..8], [0; 8]);
    assert_eq!(map[8..], [1; 8]);
}

#[test]
fn q_proj_rows_are_q_then_gate_per_head() {
    let qg: Vec<f32> = (0..8).map(|v| v as f32).collect(); // 2 heads x [q(2) | gate(2)]
    let (q, gate) = split_q_gate(&qg, 2, 2);
    assert_eq!(q, [0.0, 1.0, 4.0, 5.0]);
    assert_eq!(gate, [2.0, 3.0, 6.0, 7.0]);
}

#[test]
fn attention_weights_positions_by_softmax_over_scaled_scores() {
    // One kv head, hd 2, two positions; scores 0 and 2 * scale.
    let cache = KvCache {
        k: vec![0.0, 0.0, 1.0, 0.0],
        v: vec![10.0, 0.0, 0.0, 20.0],
        len: 2,
    };
    let out = head_attend(&cache, 0, 1, &[2.0, 0.0], 0.5, Precision::F32);
    let p1 = 1.0 / (1.0 + (-1.0_f32).exp()); // softmax([0, 1])
    assert_close(&out, &[10.0 * (1.0 - p1), 20.0 * p1], 1e-6);
}

#[test]
fn single_position_attention_returns_gated_value() {
    // hidden 4, 2 heads share one kv head, hd 4. q/k are zero, so the softmax
    // over one position is 1 and out = v * sigmoid(0) = v / 2 per head; the
    // o_proj sums the two heads' halves back to v.
    let cfg = tiny_config(&|_| {});
    let eye = |rows: usize, cols: usize| {
        let mut m = vec![0.0; rows * cols];
        for i in 0..rows.min(cols) {
            m[i * cols + i] = 1.0;
        }
        m
    };
    let mut o = vec![0.0_f32; 4 * 8];
    for i in 0..4 {
        o[i * 8 + i] = 1.0;
        o[i * 8 + 4 + i] = 1.0;
    }
    let w = AttentionWeights {
        q_proj: Mat::from_f32(16, 4, &[0.0; 64]),
        k_proj: Mat::from_f32(4, 4, &[0.0; 16]),
        v_proj: Mat::from_f32(4, 4, &eye(4, 4)),
        o_proj: Mat::from_f32(4, 8, &o),
        q_norm: vec![0.0; 4],
        k_norm: vec![0.0; 4],
    };
    let mut cache = KvCache::default();
    let x = [0.5, -1.0, 2.0, 4.0];
    let out = attention_step(
        &cfg,
        &w,
        &mut cache,
        &x,
        0,
        Precision::F32,
        Summation::Sequential,
    );
    assert_close(&out, &x, 1e-6);
    assert_eq!(cache.len, 1);
}

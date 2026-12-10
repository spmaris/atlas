use super::super::math::Precision;
use super::super::norms::{gated_rms_norm, l2_norm, rms_norm};
use super::assert_close;

#[test]
fn zero_centred_rms_norm_uses_one_plus_weight() {
    let inv = 1.0 / (12.5_f32 + 1e-6).sqrt();
    let out = rms_norm(&[3.0, 4.0], &[0.0, 1.0], 2, 1e-6, Precision::F32);
    assert_close(&out, &[3.0 * inv, 4.0 * inv * 2.0], 1e-6);
}

#[test]
fn group_norm_normalises_each_chunk_separately() {
    let out = rms_norm(&[3.0, 4.0, 30.0, 40.0], &[0.0; 4], 2, 1e-6, Precision::F32);
    assert_close(&out[..2], &out[2..], 1e-5);
    let whole = rms_norm(&[3.0, 4.0, 30.0, 40.0], &[0.0; 4], 4, 1e-6, Precision::F32);
    assert!(whole[0] < out[0]); // a single group is dominated by the large chunk
}

#[test]
fn bf16_norm_output_is_representable() {
    let out = rms_norm(
        &[0.3, -1.7, 2.9],
        &[0.1, 0.2, 0.3],
        3,
        1e-6,
        Precision::Bf16,
    );
    assert!(out.iter().all(|v| v.to_bits() & 0xFFFF == 0));
}

#[test]
fn l2_norm_puts_epsilon_inside_the_root() {
    assert_close(&l2_norm(&[3.0, 4.0], 0.0), &[0.6, 0.8], 1e-6);
    let inv = 1.0 / (25.0_f32 + 1.0).sqrt();
    assert_close(&l2_norm(&[3.0, 4.0], 1.0), &[3.0 * inv, 4.0 * inv], 1e-6);
}

#[test]
fn gated_norm_has_plain_weight_and_sigmoid_gate() {
    // z = 0 -> sigmoid 0.5; weight 2 is a plain multiplier (not 1 + 2).
    let inv = 1.0 / (12.5_f32 + 1e-6).sqrt();
    let out = gated_rms_norm(&[3.0, 4.0], &[2.0, 2.0], &[0.0, 0.0], 1e-6, Precision::F32);
    assert_close(&out, &[3.0 * inv, 4.0 * inv], 1e-6);
}

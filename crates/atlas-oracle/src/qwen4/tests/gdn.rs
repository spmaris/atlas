use super::super::gated_delta_net::{conv_step, delta_step};
use super::super::math::{Precision, silu};
use super::assert_close;

#[test]
fn delta_rule_writes_then_corrects_the_state() {
    // key_dim 2, value_dim 2, no decay (g = 0), beta 1.
    let mut s = vec![0.0; 4];
    let out = delta_step(&mut s, &[1.0, 0.0], &[1.0, 0.0], &[2.0, 3.0], 0.0, 1.0);
    assert_eq!(s, [2.0, 3.0, 0.0, 0.0]);
    assert_eq!(out, [2.0, 3.0]);
    // Same key again: kv = [2, 3], delta = v - kv = [2, 2].
    let out = delta_step(&mut s, &[1.0, 0.0], &[1.0, 0.0], &[4.0, 5.0], 0.0, 1.0);
    assert_eq!(s, [4.0, 5.0, 0.0, 0.0]);
    assert_eq!(out, [4.0, 5.0]);
}

#[test]
fn delta_rule_applies_decay_and_beta() {
    let mut s = vec![2.0, 4.0, 0.0, 0.0];
    // decay 0.5 -> S[0] = [1, 2]; kv = [1, 2]; delta = (v - kv) * 0.5.
    let out = delta_step(
        &mut s,
        &[0.0, 1.0],
        &[1.0, 0.0],
        &[3.0, 2.0],
        0.5_f32.ln(),
        0.5,
    );
    assert_close(&s, &[2.0, 2.0, 0.0, 0.0], 1e-6);
    assert_close(&out, &[0.0, 0.0], 1e-6); // q reads key row 1, which is empty
}

#[test]
fn conv_taps_pair_oldest_first_and_the_tail_keeps_raw_inputs() {
    let w = [1.0, 2.0, 3.0, 4.0]; // one channel, kernel 4
    let mut tail = [0.0; 3];
    let a = conv_step(&w, &mut tail, &[1.0], 4, Precision::F32);
    assert_close(&a, &[silu(4.0)], 1e-6); // only the newest tap sees x
    assert_eq!(tail, [0.0, 0.0, 1.0]);
    let b = conv_step(&w, &mut tail, &[0.0], 4, Precision::F32);
    assert_close(&b, &[silu(3.0)], 1e-6); // the input is now one step old
    let c = conv_step(&w, &mut tail, &[0.0], 4, Precision::F32);
    assert_close(&c, &[silu(2.0)], 1e-6);
    let d = conv_step(&w, &mut tail, &[0.0], 4, Precision::F32);
    assert_close(&d, &[silu(1.0)], 1e-6); // oldest tap
    assert_eq!(tail, [0.0; 3]);
}

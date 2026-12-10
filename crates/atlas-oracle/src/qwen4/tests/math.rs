use super::super::math::{Mat, Precision, Summation, sigmoid, silu, softplus};

#[test]
fn bf16_rounding_is_nearest_even() {
    let half_ulp = 1.0 + 2.0_f32.powi(-8); // exact tie between 1.0 and 1.0078125
    assert_eq!(Precision::Bf16.r(half_ulp), 1.0);
    let tie_up = 1.0 + 3.0 * 2.0_f32.powi(-8); // tie between 1.0078125 and 1.015625
    assert_eq!(Precision::Bf16.r(tie_up), 1.015625);
    assert_eq!(Precision::F32.r(half_ulp), half_ulp);
}

#[test]
fn activations_match_their_definitions() {
    assert_eq!(sigmoid(0.0), 0.5);
    assert_eq!(silu(0.0), 0.0);
    assert!((silu(1.0) - 0.731_058_6).abs() < 1e-6);
    assert_eq!(softplus(25.0), 25.0); // linear above the threshold
    assert!((softplus(0.0) - std::f32::consts::LN_2).abs() < 1e-6);
}

#[test]
fn matvec_blocks_equal_the_naive_chain_bit_for_bit() {
    let (rows, cols) = (11, 37); // one 8-row block plus a 3-row remainder
    let values: Vec<f32> = (0..rows * cols)
        .map(|i| ((i * 7919 % 211) as f32 - 100.0) / 37.0)
        .collect();
    let m = Mat::from_f32(rows, cols, &values);
    let x: Vec<f32> = (0..cols)
        .map(|i| ((i * 31 % 17) as f32 - 8.0) / 3.0)
        .collect();
    let got = m.matvec_raw(0, rows, &x, Summation::Sequential);
    for (r, value) in got.iter().enumerate() {
        let mut acc = 0.0_f32;
        for (w, xv) in m.row(r).iter().zip(&x) {
            acc += crate::formats::bf16_to_f32(*w) * xv;
        }
        assert_eq!(value.to_bits(), acc.to_bits(), "row {r}");
    }
    let sub = m.matvec_raw(2, 9, &x, Summation::Sequential);
    assert_eq!(sub, got[2..11]);
}

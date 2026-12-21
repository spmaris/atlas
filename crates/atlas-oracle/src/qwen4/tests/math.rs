use super::super::math::{
    Mat, Precision, SUMMATION_GROUP, SUMMATION_LANES, Summation, parallel_dot_fused, parallel_sum,
    sigmoid, silu, softplus,
};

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

fn int8_case(rows: usize, cols: usize) -> (Mat, Vec<i8>, Vec<f32>, Vec<f32>) {
    let codes: Vec<i8> = (0..rows * cols)
        .map(|i| ((i * 7919 % 255) as i32 - 127) as i8)
        .collect();
    let mut scales: Vec<f32> = (0..rows).map(|r| 0.003 + r as f32 * 0.0171).collect();
    scales[rows / 2] = 0.0;
    let x: Vec<f32> = (0..cols)
        .map(|i| ((i * 31 % 17) as f32 - 8.0) / 3.0 + 1e-3 * i as f32)
        .collect();
    let m = Mat::new_int8(rows, cols, codes.clone(), scales.clone());
    (m, codes, scales, x)
}

fn int8_reference(codes: &[i8], scales: &[f32], cols: usize, n: usize, x: &[f32]) -> f32 {
    // Independent model: lane `(k / 8) % LANES` takes each term with one fused multiply-add.
    let mut lanes = vec![0.0_f32; SUMMATION_LANES];
    for k in 0..cols {
        let lane = (k / SUMMATION_GROUP) % SUMMATION_LANES;
        lanes[lane] = f32::from(codes[n * cols + k]).mul_add(x[k], lanes[lane]);
    }
    let mut width = SUMMATION_LANES;
    while width > 1 {
        width /= 2;
        for j in 0..width {
            lanes[j] = lanes[2 * j] + lanes[2 * j + 1];
        }
    }
    scales[n] * lanes[0]
}

#[test]
fn int8_matvec_is_scale_times_fused_parallel_sum_of_code_products() {
    for (rows, cols) in [(5, 8), (9, 13), (4, 37), (6, 600), (3, 1031)] {
        let (m, codes, scales, x) = int8_case(rows, cols);
        // The summation setting does not change an int8 product.
        let seq = m.matvec_raw(0, rows, &x, Summation::Sequential);
        let par = m.matvec_raw(0, rows, &x, Summation::Parallel);
        for n in 0..rows {
            let want = int8_reference(&codes, &scales, cols, n, &x);
            assert_eq!(seq[n].to_bits(), want.to_bits(), "{rows}x{cols} row {n}");
            assert_eq!(par[n].to_bits(), want.to_bits(), "{rows}x{cols} row {n}");
        }
        assert_eq!(seq[rows / 2], 0.0, "zero-scale row");
        let (row0, count) = (2, rows - 3);
        let sub = m.matvec_raw(row0, count, &x, Summation::Sequential);
        assert_eq!(sub, seq[row0..row0 + count], "{rows}x{cols} row range");
    }
}

#[test]
fn int8_linear_rounds_the_scaled_sum_in_both_modes() {
    let (rows, cols) = (7, 70);
    let (m, codes, scales, x) = int8_case(rows, cols);
    for mode in [Precision::Bf16, Precision::F32] {
        let full = m.linear(&x, mode, Summation::Sequential);
        let part = m.linear_rows(3, 4, &x, mode, Summation::Parallel);
        for (n, got) in full.iter().enumerate() {
            let want = mode.r(int8_reference(&codes, &scales, cols, n, &x));
            assert_eq!(got.to_bits(), want.to_bits(), "{mode:?} row {n}");
        }
        assert_eq!(part, full[3..7], "{mode:?} row range");
    }
}

/// Deterministic codes in `-127..=127` and inputs of mixed sign and magnitude.
fn dot_case(n: usize, seed: u32) -> (Vec<i8>, Vec<f32>) {
    let mut state = seed;
    let mut next = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        state >> 8
    };
    let codes = (0..n)
        .map(|_| (next() % 255) as i32 - 127)
        .map(|c| c as i8)
        .collect();
    let x = (0..n)
        .map(|_| (next() % 200_001) as f32 / 20_000.0 - 5.0)
        .collect();
    (codes, x)
}

fn multiply_then_add(codes: &[i8], x: &[f32]) -> f32 {
    let products: Vec<f32> = codes
        .iter()
        .zip(x)
        .map(|(c, v)| f32::from(*c) * v)
        .collect();
    parallel_sum(&products)
}

#[test]
fn fused_lane_sum_equals_multiply_then_add_for_bf16_inputs() {
    // A 7-bit code times a BF16 value has at most 16 significant bits, so the product is exact in f32.
    for n in [1, 7, 8, 9, 63, 513, 2049, 4099] {
        let (codes, x) = dot_case(n, 17 + n as u32);
        let x: Vec<f32> = x.iter().map(|v| Precision::Bf16.r(*v)).collect();
        assert_eq!(
            parallel_dot_fused(&codes, &x).to_bits(),
            multiply_then_add(&codes, &x).to_bits(),
            "n={n}"
        );
    }
}

#[test]
fn fused_lane_sum_differs_from_multiply_then_add_for_unrounded_f32_inputs() {
    let differing = (0..32_u32)
        .filter(|seed| {
            let (codes, x) = dot_case(2049, 1000 + seed);
            parallel_dot_fused(&codes, &x).to_bits() != multiply_then_add(&codes, &x).to_bits()
        })
        .count();
    assert!(
        differing > 0,
        "no seeded F32 case separates fused from unfused"
    );
}

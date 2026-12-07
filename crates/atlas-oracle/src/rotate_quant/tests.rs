use super::{fake_quant_fp4, hadamard_rotate};
use crate::config::NumericsMode;

fn lcg_row(n: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    (0..n)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 40) as f32 / (1_u64 << 24) as f32) * 4.0 - 2.0
        })
        .collect()
}

/// Expected values from the explicit Sylvester matrix
/// `H[i][j] = (-1)^popcount(i & j)`, scaled by `n^-0.5`, in f64.
#[test]
fn hadamard_matches_the_explicit_sylvester_matrix() {
    for n in [1_usize, 2, 8, 64, 128] {
        let x = lcg_row(n, n as u64);
        let mut actual = x.clone();
        hadamard_rotate(&mut actual, NumericsMode::F32).expect("power of two");
        for (i, got) in actual.iter().enumerate() {
            let mut sum = 0.0_f64;
            for (j, value) in x.iter().enumerate() {
                let sign = if (i & j).count_ones() % 2 == 0 {
                    1.0
                } else {
                    -1.0
                };
                sum += sign * f64::from(*value);
            }
            let expected = sum / (n as f64).sqrt();
            assert!(
                (f64::from(*got) - expected).abs() < 1e-5,
                "n {n} index {i}: {got} vs {expected}"
            );
        }
    }
}

#[test]
fn hadamard_rejects_non_power_of_two() {
    let mut x = vec![1.0_f32; 6];
    assert!(hadamard_rotate(&mut x, NumericsMode::F32).is_err());
}

fn quant(values: &[(usize, f32)]) -> Vec<f32> {
    let mut row = vec![0.0_f32; 32];
    for (index, value) in values {
        row[*index] = *value;
    }
    fake_quant_fp4(&mut row).expect("32 wide");
    row
}

/// E2M1 grid 0, 0.5, 1, 1.5, 2, 3, 4, 6 with scale 1 (amax 6). Ties round to
/// the even code (assumed round-to-nearest-even of the PTX cvt).
#[test]
fn fp4_snaps_to_the_e2m1_grid_with_ties_to_even() {
    let row = quant(&[
        (0, 6.0),
        (1, 5.0),
        (2, 2.5),
        (3, 0.25),
        (4, 1.25),
        (5, 3.5),
        (6, 0.75),
        (7, 2.9),
        (8, -5.0),
        (9, -0.4),
    ]);
    let expected = [6.0, 4.0, 2.0, 0.0, 1.0, 4.0, 1.0, 3.0, -4.0, -0.5];
    assert_eq!(&row[..10], &expected);
    assert!(row[10..].iter().all(|v| *v == 0.0));
}

#[test]
fn fp4_scale_is_a_power_of_two_not_below_amax_over_six() {
    // amax 12 -> scale 2; amax 6.5 -> 6.5/6 > 1 -> scale 2.
    let row = quant(&[(0, 12.0), (1, 2.0), (2, -3.0)]);
    assert_eq!(&row[..3], &[12.0, 2.0, -3.0]);
    let row = quant(&[(0, 6.5), (1, 3.25)]);
    assert_eq!(&row[..2], &[6.0, 3.0]);
}

#[test]
fn fp4_blocks_are_independent_and_all_zero_stays_zero() {
    let mut row = vec![0.0_f32; 64];
    row[0] = 6.0;
    row[32] = 0.5;
    fake_quant_fp4(&mut row).expect("64 wide");
    assert_eq!(row[0], 6.0);
    assert_eq!(row[32], 0.5);
    assert!(row[1..32].iter().all(|v| *v == 0.0));
}

#[test]
fn fp4_rejects_bad_widths() {
    assert!(fake_quant_fp4(&mut []).is_err());
    assert!(fake_quant_fp4(&mut [1.0; 33]).is_err());
}

//! Expected values are worked out by hand from the formulas in `kernel.py`.
use atlas_oracle::config::NumericsMode::UpstreamQat;
use atlas_oracle::deepseek_v41::matrix::{QuantFormat, QuantMatrix};
use atlas_oracle::deepseek_v41::quantisers::{
    Fp4Scale, fake_quantise_fp4, fake_quantise_fp8, fp4_scale, fp8_code_value, fp8_scale, round_fp4,
};
use atlas_oracle::formats::{bf16_round, e2m1_decode, e4m3_decode};

const HALF: f32 = 0.5;

fn power(exponent: i32) -> f32 {
    2.0_f32.powi(exponent)
}

/// A group of `width` values: `values`, then zeros.
fn group(width: usize, values: &[f32]) -> Vec<f32> {
    let mut group = values.to_vec();
    group.resize(width, 0.0);
    group
}

fn fp8(values: &[f32]) -> Vec<f32> {
    let mut x = group(32, values);
    fake_quantise_fp8(&mut x, UpstreamQat);
    x.truncate(values.len());
    x
}

fn fp4(width: usize, kind: Fp4Scale, values: &[f32]) -> Vec<f32> {
    let mut x = group(width, values);
    fake_quantise_fp4(&mut x, width, kind, UpstreamQat);
    x.truncate(values.len());
    x
}

#[test]
fn zero_groups_stay_zero_with_the_floor_scales() {
    // ceil(log2(1e-4 / 448)) = ceil(-22.09) = -22.
    assert_eq!(fp8_scale(&[0.0; 32]), power(-22));
    assert_eq!(fp4_scale(&[0.0; 32], Fp4Scale::PowerOfTwo), power(-126));
    assert_eq!(fp4_scale(&[0.0; 16], Fp4Scale::E4m3), power(-9));
    assert_eq!(fp8(&[0.0; 32]), [0.0; 32]);
    assert_eq!(fp4(32, Fp4Scale::PowerOfTwo, &[0.0; 32]), [0.0; 32]);
    assert_eq!(fp4(16, Fp4Scale::E4m3, &[0.0; 16]), [0.0; 16]);
}

#[test]
fn fp8_scale_is_the_power_of_two_not_below() {
    for exponent in [-10, -1, 0, 3] {
        let top = 448.0 * power(exponent);
        assert_eq!(fp8_scale(&[top, -1e-9]), power(exponent));
        // The next larger BF16 value needs the next power of two.
        let above = f32::from_bits(top.to_bits() + (1 << 16));
        assert_eq!(fp8_scale(&[-above]), power(exponent + 1));
    }
}

#[test]
fn fp8_rounds_to_nearest_with_ties_to_the_even_code() {
    // Scale 1: E4M3 steps by 1 in 8..16, by 32 in 256..448.
    assert_eq!(
        fp8(&[448.0, 8.5, 9.5, -8.5, 10.25, 304.0, 336.0, 431.0]),
        [448.0, 8.0, 10.0, -8.0, 10.0, 320.0, 320.0, 416.0]
    );
    // Subnormal E4M3 values step by 2^-9.
    let step = power(-9);
    assert_eq!(
        fp8(&[
            448.0,
            step,
            HALF * step,
            1.5 * step,
            0.75 * step,
            7.5 * step
        ]),
        [448.0, step, 0.0, 2.0 * step, step, 8.0 * step]
    );
}

#[test]
fn fp8_code_value_saturates() {
    assert_eq!(fp8_code_value(1000.0, 1.0), 448.0);
    assert_eq!(fp8_code_value(-1000.0, 1.0), -448.0);
}

#[test]
fn fp8_groups_of_32_are_scaled_apart() {
    // Scale 1024 leaves nothing of 1.0 next to the large value: 2^-10 is a
    // tie between 0 and 2^-9. The second group does not see that value.
    let mut x = vec![1.0; 64];
    x[0] = 448.0 * 1024.0;
    fake_quantise_fp8(&mut x, UpstreamQat);
    assert_eq!((x[0], x[31], x[32]), (448.0 * 1024.0, 0.0, 1.0));
}

#[test]
fn fp4_rounds_to_nearest_with_ties_to_the_even_code() {
    let cases = [
        (0.0, 0.0),
        (0.25, 0.0),
        (0.250_1, 0.5),
        (0.75, 1.0),
        (1.25, 1.0),
        (1.75, 2.0),
        (2.5, 2.0),
        (2.500_1, 3.0),
        (3.5, 4.0),
        (5.0, 4.0),
        (5.000_1, 6.0),
        (6.0, 6.0),
        (1e-40, 0.0),
    ];
    for (x, rounded) in cases {
        assert_eq!(round_fp4(x), rounded, "{x}");
        assert_eq!(round_fp4(-x), -rounded, "-{x}");
    }
    // Against a search over all codes, away from ties.
    for step in 0..6000 {
        let x = step as f32 * 0.001 + 0.000_3;
        let nearest = (0..8_u8)
            .map(e2m1_decode)
            .min_by(|a, b| (a - x).abs().total_cmp(&(b - x).abs()));
        assert_eq!(Some(round_fp4(x)), nearest, "{x}");
    }
}

#[test]
fn fp4_with_power_of_two_scale() {
    for exponent in [-20, 0, 5] {
        let scale = power(exponent);
        assert_eq!(fp4_scale(&[6.0 * scale], Fp4Scale::PowerOfTwo), scale);
        let above = f32::from_bits((6.0 * scale).to_bits() + (1 << 16));
        assert_eq!(fp4_scale(&[above], Fp4Scale::PowerOfTwo), 2.0 * scale);
    }
    // Largest value 7: scale 2, so 7 -> 3.5 -> 4 -> 8.
    assert_eq!(
        fp4(32, Fp4Scale::PowerOfTwo, &[7.0, 0.5, 1.5, -5.0, 6.5]),
        [8.0, 0.0, 2.0, -4.0, 6.0]
    );
    // A subnormal group maximum is raised to 6 * 2^-126.
    let tiny = power(-130);
    assert_eq!(fp4_scale(&[tiny], Fp4Scale::PowerOfTwo), power(-126));
    assert_eq!(fp4(32, Fp4Scale::PowerOfTwo, &[tiny]), [0.0]);
}

#[test]
fn fp4_with_e4m3_scale() {
    // 7 / 6 = 1.1667 lies between 1.125 and 1.25 and rounds down, so the
    // largest value is cut to 6 * 1.125.
    assert_eq!(fp4_scale(&[7.0], Fp4Scale::E4m3), 1.125);
    assert_eq!(
        fp4(16, Fp4Scale::E4m3, &[7.0, -7.0, 1.0]),
        [6.75, -6.75, 1.125]
    );
    // 6.375 / 6 = 1.0625 is a tie between 1.0 and 1.125: even code, 1.0.
    assert_eq!(fp4_scale(&[6.375], Fp4Scale::E4m3), 1.0);
    // 7.125 / 6 = 1.1875 is a tie between 1.125 and 1.25: even code, 1.25.
    assert_eq!(fp4_scale(&[7.125], Fp4Scale::E4m3), 1.25);
    // The scale is a power of two only by chance, unlike the other kind.
    assert_eq!(fp4_scale(&[7.0], Fp4Scale::PowerOfTwo), 2.0);
    // Largest scale: 6 * 448.
    assert_eq!(fp4_scale(&[6.0 * 448.0], Fp4Scale::E4m3), 448.0);
    // Subnormal scales step by 2^-9; below the first one the floor holds.
    let step = power(-9);
    assert_eq!(fp4_scale(&[6.0 * 3.0 * step], Fp4Scale::E4m3), 3.0 * step);
    assert_eq!(fp4_scale(&[6.0 * 2.5 * step], Fp4Scale::E4m3), 2.0 * step);
    assert_eq!(fp4_scale(&[0.1 * step], Fp4Scale::E4m3), step);
    assert_eq!(fp4(16, Fp4Scale::E4m3, &[0.3 * step]), [HALF * step]);
}

#[test]
fn fp4_result_is_stored_in_bf16() {
    // Scale 1.125 times code 3 is exact; every product is a BF16 number.
    for code in 0..0x7F_u8 {
        let scale = e4m3_decode(code);
        for nibble in 0..8 {
            let value = scale * e2m1_decode(nibble);
            assert_eq!(bf16_round(value), value);
        }
    }
}

/// 64 x 64 weights: every 32 x 32 block of FP8 weights has its own scale, and
/// so has every row and 32 columns of FP4 weights.
#[test]
fn weight_scales_follow_their_blocks() {
    let one = 0x38; // E4M3 1.0
    let exponents = [127_u8, 128, 129, 130];
    let fp8 = QuantMatrix {
        format: QuantFormat::Fp8,
        out: 64,
        inp: 64,
        codes: vec![one; 64 * 64],
        scales: exponents.to_vec(),
    };
    for (row, left, right) in [
        (0, 1.0, 2.0),
        (31, 1.0, 2.0),
        (32, 4.0, 8.0),
        (63, 4.0, 8.0),
    ] {
        let values = fp8.row_values(row);
        assert_eq!((values[0], values[31]), (left, left));
        assert_eq!((values[32], values[63]), (right, right));
    }
    let output = fp8.product(&[1.0; 64], UpstreamQat);
    assert_eq!((output[0], output[63]), (32.0 * 3.0, 32.0 * 12.0));

    let fp4 = QuantMatrix {
        format: QuantFormat::Fp4,
        out: 2,
        inp: 64,
        // Low half first: 1.0 (code 2), then -0.5 (code 9).
        codes: vec![0x92; 64],
        scales: exponents.to_vec(),
    };
    let values = fp4.row_values(1);
    assert_eq!((values[0], values[1], values[32]), (4.0, -2.0, 8.0));
    assert_eq!(
        fp4.product(&[1.0; 64], UpstreamQat),
        [16.0 * 0.5 * 3.0, 16.0 * 0.5 * 12.0]
    );
}

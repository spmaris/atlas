//! The 4-bit expert product. One definition, shared bit for bit with the HIP
//! kernel and the oracle: per output row and 16-column block `b`,
//! `p = sum_k E2M1[code_k] * x_k` left to right from `+0.0`,
//! `s_eff = fl32(E4M3[scale_b] * tensor_scale)`, lane `b % 8` accumulates
//! `fl32(s_eff * p)` in increasing `b`, and the row is
//! `((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7))`. Nothing is fused.
use super::Rounding;

const BLOCK: usize = 16;
const LANES: usize = 8;
const MAGNITUDES: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// The E4M3 (FN variant: bias 7, no infinities, `0x7F`/`0xFF` NaN) value of a
/// scale byte; every finite value is exact in F32.
pub(crate) fn e4m3(byte: u8) -> f32 {
    let exponent = u32::from((byte >> 3) & 0xF);
    let mantissa = u32::from(byte & 7);
    let magnitude = if exponent == 15 && mantissa == 7 {
        f32::NAN
    } else if exponent == 0 {
        // mantissa / 8 * 2^-6
        mantissa as f32 * f32::from_bits((127 - 9) << 23)
    } else {
        // (1 + mantissa / 8) * 2^(exponent - 7)
        (8 + mantissa) as f32 * f32::from_bits((127 + exponent - 10) << 23)
    };
    if byte & 0x80 != 0 {
        -magnitude
    } else {
        magnitude
    }
}

fn e2m1(nibble: u8) -> f32 {
    let magnitude = MAGNITUDES[usize::from(nibble & 7)];
    if nibble & 8 != 0 {
        -magnitude
    } else {
        magnitude
    }
}

/// `rows` outputs of a `[rows, cols]` matrix of E2M1 nibbles (`cols / 2` bytes
/// per row) with `cols / 16` scale bytes per row. `cols` is a multiple of 16.
pub(crate) fn e2m1_matvec(
    codes: &[u8],
    scales: &[u8],
    tensor_scale: f32,
    x: &[f32],
    rows: usize,
    cols: usize,
    rounding: Rounding,
) -> Vec<f32> {
    let blocks = cols / BLOCK;
    (0..rows)
        .map(|row| {
            let mut lanes = [0.0_f32; LANES];
            for block in 0..blocks {
                let s_eff = e4m3(scales[row * blocks + block]) * tensor_scale;
                let mut p = 0.0_f32;
                for pair in 0..BLOCK / 2 {
                    let byte = codes[(row * cols + block * BLOCK) / 2 + pair];
                    let k = block * BLOCK + 2 * pair;
                    p += e2m1(byte & 0xF) * x[k];
                    p += e2m1(byte >> 4) * x[k + 1];
                }
                lanes[block % LANES] += s_eff * p;
            }
            let sum = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]))
                + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));
            rounding.r(sum)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn e4m3_decodes_normals_subnormals_and_nan() {
        assert_eq!(e4m3(0x00), 0.0);
        assert_eq!(e4m3(0x01), 2.0_f32.powi(-9));
        assert_eq!(e4m3(0x07), 7.0 * 2.0_f32.powi(-9));
        assert_eq!(e4m3(0x08), 2.0_f32.powi(-6));
        assert_eq!(e4m3(0x38), 1.0);
        assert_eq!(e4m3(0xB8), -1.0);
        assert_eq!(e4m3(0x7E), 448.0);
        assert!(e4m3(0x7F).is_nan() && e4m3(0xFF).is_nan());
        assert!(e4m3(0x80).is_sign_negative() && e4m3(0x80) == 0.0);
    }

    fn one_row(codes: &[u8], scales: &[u8], ts: f32, x: &[f32]) -> f32 {
        e2m1_matvec(codes, scales, ts, x, 1, x.len(), Rounding::new(false))[0]
    }

    #[test]
    fn negative_codes_and_nibble_order() {
        // k=0 uses the low nibble (code 2 = 1.0), k=1 the high nibble (code
        // 0xF = -6.0); the other columns are zero.
        let mut codes = [0_u8; 8];
        codes[0] = 0xF2;
        let mut x = [0.0_f32; 16];
        x[0] = 3.0;
        x[1] = 2.0;
        // p = 3 - 12 = -9, scale 1.0 * ts 0.5.
        assert_eq!(one_row(&codes, &[0x38], 0.5, &x), -4.5);
    }

    #[test]
    fn subnormal_scale_and_tensor_scale() {
        let mut codes = [0_u8; 8];
        codes[0] = 0x02; // k=0: 1.0
        let mut x = [0.0_f32; 16];
        x[0] = 1.0;
        // E4M3 0x01 = 2^-9, times ts 4 = 2^-7.
        assert_eq!(one_row(&codes, &[0x01], 4.0, &x), 2.0_f32.powi(-7));
    }

    #[test]
    fn lane_order_changes_the_result() {
        // Block 0 contributes 2^24, blocks 1..=3 contribute 1.0 each. The lane
        // definition gives (2^24 + 1 -> 2^24) + (1 + 1) = 2^24 + 2, while a
        // left-to-right chain over the blocks loses every 1.0 and stays 2^24.
        let cols = 4 * 16;
        let mut codes = vec![0_u8; cols / 2];
        let mut x = vec![0.0_f32; cols];
        codes[0] = 0x06; // 4.0
        x[0] = 2.0_f32.powi(22);
        for block in 1..4 {
            codes[block * 8] = 0x02; // 1.0
            x[block * 16] = 1.0;
        }
        let got = one_row(&codes, &[0x38; 4], 1.0, &x);
        assert_eq!(got, 2.0_f32.powi(24) + 2.0);
        let chain = (1..4).fold(2.0_f32.powi(24), |acc, _| acc + 1.0);
        assert_eq!(chain, 2.0_f32.powi(24));
    }

    #[test]
    fn rounds_to_bf16_when_asked() {
        let mut codes = [0_u8; 8];
        codes[0] = 0x02;
        let mut x = [0.0_f32; 16];
        x[0] = 1.0 + 2.0_f32.powi(-10);
        let scales = [0x38_u8];
        let rounded = e2m1_matvec(&codes, &scales, 1.0, &x, 1, 16, Rounding::new(true))[0];
        assert_eq!(rounded, 1.0);
        assert_eq!(one_row(&codes, &scales, 1.0, &x), x[0]);
    }
}

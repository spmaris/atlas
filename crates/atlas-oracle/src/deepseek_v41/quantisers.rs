//! The activation quantisers of `kernel.py`: scale per group, round, multiply
//! back. The E4M3, E8M0 and BF16 codecs come from `crate::formats`; they were
//! checked line by line against `convert.py` and `kernel.py` of V4.1.
//!
//! Emulation limit: the reference multiplies by the constants `1/448` and
//! `1/6` as printed by its code generator. They are taken here as the nearest
//! f32 values.
use crate::config::NumericsMode;
use crate::formats::{bf16_round, e2m1_decode, e4m3_decode, e4m3_encode};

use super::config::QUANT_BLOCK;

const FP8_MAX: f32 = 448.0;
const FP4_MAX: f32 = 6.0;
/// Smallest group maximum of the FP8 quantiser (kernel.py:76).
const FP8_FLOOR: f32 = 1e-4;
/// `2^-126`, the smallest normal f32 and so the smallest E8M0 scale used.
const SMALLEST_NORMAL: f32 = f32::MIN_POSITIVE;
/// `2^-9`, the smallest positive E4M3 value.
const SMALLEST_E4M3: f32 = 1.0 / 512.0;
/// Group width of the compressed rows (model.py:761).
pub const COMPRESSED_ROW_GROUP: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fp4Scale {
    /// Power of two, not below `max / 6`: index queries and keys.
    PowerOfTwo,
    /// `max / 6` rounded to the nearest E4M3 value: compressed rows.
    E4m3,
}

/// `fast_pow2(fast_log2_ceil(x))` (kernel.py:22-37): the smallest power of two
/// not below a normal positive `x`, from its exponent bits.
fn power_of_two_ceiling(x: f32) -> f32 {
    let bits = x.to_bits();
    let exponent = (bits >> 23) & 0xFF;
    let round_up = u32::from(bits & 0x007F_FFFF != 0);
    f32::from_bits((exponent + round_up) << 23)
}

fn largest_magnitude(group: &[f32]) -> f32 {
    group.iter().fold(0.0_f32, |top, x| top.max(x.abs()))
}

/// Scale of one FP8 activation group (kernel.py:75-78, `round_scale` on).
pub fn fp8_scale(group: &[f32]) -> f32 {
    power_of_two_ceiling(largest_magnitude(group).max(FP8_FLOOR) * (1.0 / FP8_MAX))
}

/// `x` in units of `scale`, rounded to E4M3.
pub fn fp8_code_value(x: f32, scale: f32) -> f32 {
    e4m3_decode(e4m3_encode((x / scale).clamp(-FP8_MAX, FP8_MAX)))
}

/// `act_quant(..., inplace=True)` over groups of 32.
pub fn fake_quantise_fp8(x: &mut [f32], mode: NumericsMode) {
    if mode == NumericsMode::F32 {
        return;
    }
    for group in x.chunks_mut(QUANT_BLOCK) {
        let scale = fp8_scale(group);
        for value in group {
            *value = bf16_round(fp8_code_value(*value, scale) * scale);
        }
    }
}

/// The nearest E2M1 value of a number in `-6..=6`, ties to the even code.
pub fn round_fp4(x: f32) -> f32 {
    let magnitude = x.abs();
    let mut code = 0_u8;
    while code < 7 {
        let middle = (e2m1_decode(code) + e2m1_decode(code + 1)) / 2.0;
        let above = magnitude > middle || (magnitude == middle && code % 2 == 1);
        if !above {
            break;
        }
        code += 1;
    }
    e2m1_decode(code).copysign(x)
}

/// Scale of one FP4 activation group (kernel.py:159-166).
pub fn fp4_scale(group: &[f32], kind: Fp4Scale) -> f32 {
    let top = largest_magnitude(group);
    match kind {
        Fp4Scale::PowerOfTwo => {
            power_of_two_ceiling(top.max(FP4_MAX * SMALLEST_NORMAL) * (1.0 / FP4_MAX))
        }
        Fp4Scale::E4m3 => e4m3_decode(e4m3_encode(top.max(FP4_MAX * SMALLEST_E4M3) / FP4_MAX)),
    }
}

/// `fp4_act_quant(..., inplace=True)` over groups of `group` values.
pub fn fake_quantise_fp4(x: &mut [f32], group: usize, kind: Fp4Scale, mode: NumericsMode) {
    if mode == NumericsMode::F32 {
        return;
    }
    for values in x.chunks_mut(group) {
        let scale = fp4_scale(values, kind);
        for value in values {
            let code = round_fp4((*value / scale).clamp(-FP4_MAX, FP4_MAX));
            *value = bf16_round(code * scale);
        }
    }
}

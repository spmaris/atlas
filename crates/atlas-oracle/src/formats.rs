use std::sync::OnceLock;

const FP8_MAX: f32 = 448.0;
/// `fp8_max_inv = 1 / fp8_max` (kernel.py:60) as the f32 constant the kernel
/// multiplies by. Emulation limit: the tilelang code generator prints this
/// constant as a decimal literal; if it truncates digits, blocks whose
/// `amax / 448` sits within a few ulp of a power of two can pick the other
/// exponent.
const FP8_MAX_INV: f32 = 1.0 / FP8_MAX;
/// `T.max(amax_local[i], 1e-4)` (kernel.py:~77).
const AMAX_FLOOR: f32 = 1e-4;

/// Decodes one `float8_e4m3fn` byte: 1 sign, 4 exponent (bias 7), 3 mantissa
/// bits; no infinities; `S.1111.111` is NaN; exponent 0 is subnormal.
pub fn e4m3_decode(code: u8) -> f32 {
    let sign = if code & 0x80 != 0 { -1.0_f32 } else { 1.0_f32 };
    let exponent = i32::from((code >> 3) & 0x0F);
    let mantissa = f32::from(code & 0x07);
    if exponent == 0x0F && (code & 0x07) == 0x07 {
        return f32::NAN;
    }
    if exponent == 0 {
        return sign * (mantissa / 8.0) * 2.0_f32.powi(-6);
    }
    sign * (1.0 + mantissa / 8.0) * 2.0_f32.powi(exponent - 7)
}

pub fn e4m3_lut() -> &'static [f32; 256] {
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut table = [0.0_f32; 256];
        for (code, slot) in table.iter_mut().enumerate() {
            *slot = e4m3_decode(code as u8);
        }
        table
    })
}

/// Encodes an f32 to E4M3 with round-to-nearest-even and saturation to
/// +-448 (the `T.Cast(FP8, ...)` of kernel.py, which is a satfinite cast).
/// NaN maps to `0x7F`. The sign bit is kept, including for values that round
/// to zero.
pub fn e4m3_encode(x: f32) -> u8 {
    if x.is_nan() {
        return 0x7F;
    }
    let sign: u8 = if x.is_sign_negative() { 0x80 } else { 0x00 };
    let magnitude = x.abs();
    if magnitude >= FP8_MAX {
        return 0x7E | sign;
    }
    let lut = e4m3_lut();
    let positive = &lut[..0x7F];
    // Number of table entries <= magnitude; entry 0 is 0.0 so this is >= 1.
    let upper_count = positive.partition_point(|&value| value <= magnitude);
    let lower = upper_count - 1;
    let lower_value = positive[lower];
    let upper_value = positive[lower + 1];
    // The midpoint of two adjacent E4M3 values is exact in f32.
    let midpoint = (lower_value + upper_value) / 2.0;
    let code = if magnitude < midpoint {
        lower
    } else if magnitude > midpoint {
        lower + 1
    } else if lower % 2 == 0 {
        lower
    } else {
        lower + 1
    };
    (code as u8) | sign
}

/// Decodes `float8_e8m0fnu`: `2^(code - 127)`, NaN at 255. Code 0 is the
/// subnormal `2^-127`.
pub fn ue8m0_decode(code: u8) -> f32 {
    match code {
        0 => f32::from_bits(0x0040_0000),
        255 => f32::NAN,
        other => f32::from_bits(u32::from(other) << 23),
    }
}

/// `convert.py` `FP4_TABLE`: index 0..7 positive, 8..15 negative; index 8 is
/// `+0.0` in the table.
pub fn e2m1_decode(nibble: u8) -> f32 {
    const TABLE: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    TABLE[usize::from(nibble & 0x0F)]
}

/// Unpacks one `float4_e2m1fn_x2` byte: the low nibble is the first element
/// (convert.py: `low = x & 0x0F`, stacked first), the high nibble the second.
pub fn fp4_unpack(byte: u8) -> [f32; 2] {
    [e2m1_decode(byte & 0x0F), e2m1_decode(byte >> 4)]
}

pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Round-to-nearest-even f32 -> BF16 bit pattern (NaN stays a quiet NaN,
/// overflow rounds to infinity).
pub fn f32_to_bf16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    if x.is_nan() {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let lsb = (bits >> 16) & 1;
    (bits.wrapping_add(0x7FFF + lsb) >> 16) as u16
}

pub fn bf16_round(x: f32) -> f32 {
    bf16_to_f32(f32_to_bf16_bits(x))
}

/// `fast_round_scale(amax, fp8_max_inv)` (kernel.py:~25-37): the smallest
/// power of two not below `amax / 448`, built from the IEEE exponent bits.
pub fn fast_round_scale(amax: f32) -> f32 {
    let scaled = amax * FP8_MAX_INV;
    let bits = scaled.to_bits();
    let exponent = ((bits >> 23) & 0xFF) as i32;
    let mantissa = bits & 0x007F_FFFF;
    let log2_ceil = exponent - 127 + i32::from(mantissa != 0);
    f32::from_bits(((log2_ceil + 127) as u32) << 23)
}

#[derive(Debug, Clone, PartialEq)]
pub struct ActQuant {
    pub values: Vec<f32>,
    pub scales: Vec<f32>,
}

fn block_scale(block: &[f32]) -> f32 {
    let amax = block.iter().fold(0.0_f32, |acc, v| acc.max(v.abs()));
    fast_round_scale(amax.max(AMAX_FLOOR))
}

fn quantise_element(x: f32, scale: f32) -> f32 {
    let clamped = (x / scale).clamp(-FP8_MAX, FP8_MAX);
    e4m3_decode(e4m3_encode(clamped))
}

/// Callers guarantee `x.len()` is a multiple of `block` (the kernel asserts).
pub fn act_quant(x: &[f32], block: usize) -> ActQuant {
    let mut values = Vec::with_capacity(x.len());
    let mut scales = Vec::with_capacity(x.len().div_ceil(block));
    for chunk in x.chunks(block) {
        let scale = block_scale(chunk);
        scales.push(scale);
        for &element in chunk {
            values.push(quantise_element(element, scale));
        }
    }
    ActQuant { values, scales }
}

/// `act_quant(..., inplace=True)`: fused quantise + dequantise back to BF16
/// (kernel.py inplace branch), used for the KV non-RoPE fake-quant at block 64.
pub fn fake_quant_fp8(x: &mut [f32], block: usize) {
    for chunk in x.chunks_mut(block) {
        let scale = block_scale(chunk);
        for element in chunk.iter_mut() {
            *element = bf16_round(quantise_element(*element, scale) * scale);
        }
    }
}

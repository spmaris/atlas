use super::config::NumericsMode;
use super::error::OracleError;
use super::formats::{bf16_round, e2m1_decode};
use super::ops::bf;

pub const FP4_QUANT_BLOCK: usize = 32;
const FP4_MAX: f32 = 6.0;

/// `hadamard_transform(x, scale=x.size(-1) ** -0.5)` on one row: the
/// Sylvester-ordered Walsh-Hadamard butterfly in f32, then the scale, rounded
/// to BF16 under UpstreamQat (the library returns the input dtype). Emulation
/// limit: the CUDA kernel's internal butterfly order is not reproduced; any
/// order is exact up to f32 rounding. The row length must be a power of two.
pub fn hadamard_rotate(x: &mut [f32], mode: NumericsMode) -> Result<(), OracleError> {
    let n = x.len();
    if n == 0 || !n.is_power_of_two() {
        return Err(OracleError::InvalidShape {
            what: "hadamard row length must be a power of two",
        });
    }
    let mut half = 1;
    while half < n {
        for start in (0..n).step_by(2 * half) {
            for i in start..start + half {
                let (a, b) = (x[i], x[i + half]);
                x[i] = a + b;
                x[i + half] = a - b;
            }
        }
        half *= 2;
    }
    let scale = (n as f64).powf(-0.5) as f32;
    for value in x.iter_mut() {
        *value = bf(mode, *value * scale);
    }
    Ok(())
}

/// `T.Cast(FP4, v)` for `v` already clamped to `[-6, 6]`: round to nearest
/// E2M1 value, ties to the even code (assumed hardware behaviour, `cvt.rn`),
/// keeping the sign of zero.
fn round_to_e2m1(value: f32) -> f32 {
    let magnitude = value.abs().min(FP4_MAX);
    let mut code = 7_u8;
    for k in 0..7_u8 {
        let midpoint = (e2m1_decode(k) + e2m1_decode(k + 1)) * 0.5;
        if magnitude < midpoint {
            code = k;
            break;
        }
        if magnitude == midpoint {
            code = if k % 2 == 0 { k } else { k + 1 };
            break;
        }
    }
    e2m1_decode(code).copysign(value)
}

fn fp4_round_scale(amax: f32) -> f32 {
    let bits = (amax * (1.0_f32 / FP4_MAX)).to_bits();
    let exponent = ((bits >> 23) & 0xFF) as i32;
    let mantissa = bits & 0x007F_FFFF;
    let log2_ceil = exponent - 127 + i32::from(mantissa != 0);
    f32::from_bits(((log2_ceil + 127) as u32) << 23)
}

pub fn fake_quant_fp4(x: &mut [f32]) -> Result<(), OracleError> {
    if x.is_empty() || !x.len().is_multiple_of(FP4_QUANT_BLOCK) {
        return Err(OracleError::InvalidShape {
            what: "fp4 quantisation row must be a multiple of 32",
        });
    }
    for chunk in x.chunks_mut(FP4_QUANT_BLOCK) {
        let amax = chunk.iter().fold(0.0_f32, |acc, v| acc.max(v.abs()));
        let scale = fp4_round_scale(amax.max(FP4_MAX * f32::MIN_POSITIVE));
        for element in chunk.iter_mut() {
            let clamped = (*element / scale).clamp(-FP4_MAX, FP4_MAX);
            *element = bf16_round(round_to_e2m1(clamped) * scale);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;

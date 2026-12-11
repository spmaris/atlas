//! Rotate-half RoPE on the first `rotary_dim` dims of each head. All three
//! mRoPE axes carry the same position for text, so the table is plain
//! `cat(freqs, freqs)`. cos/sin are computed in f64, rounded to f32, then to bf16
//! (under `Bf16`) before use.
use super::math::{Precision, cos, powf, sin};

pub fn inv_freqs(theta: f32, rotary_dim: usize) -> Vec<f32> {
    (0..rotary_dim / 2)
        .map(|i| 1.0 / powf(theta, (2 * i) as f32 / rotary_dim as f32))
        .collect()
}

/// `(cos, sin)`, each `rotary_dim` wide.
pub fn cos_sin(inv: &[f32], position: usize, mode: Precision) -> (Vec<f32>, Vec<f32>) {
    let angles: Vec<f32> = inv.iter().map(|f| position as f32 * f).collect();
    let both = |f: fn(f32) -> f32| -> Vec<f32> {
        angles
            .iter()
            .chain(angles.iter())
            .map(|a| mode.r(f(*a)))
            .collect()
    };
    (both(cos), both(sin))
}

/// Rotates one head in place: pairs `(i, i + rotary/2)`, dims past
/// `rotary_dim` untouched. `rb(rb(x*cos) + rb(rot*sin))`.
pub fn apply_rope(x: &mut [f32], cos: &[f32], sin: &[f32], mode: Precision) {
    let r = cos.len();
    let half = r / 2;
    let src: Vec<f32> = x[..r].to_vec();
    for i in 0..r {
        let rot = if i < half {
            -src[i + half]
        } else {
            src[i - half]
        };
        x[i] = mode.r(mode.r(src[i] * cos[i]) + mode.r(rot * sin[i]));
    }
}

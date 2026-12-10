use atlas_core::Summation;

use super::{Rounding, ordered_sum, sigmoid, sum};

fn inv_rms(group: &[f32], eps: f32, summation: Summation) -> f32 {
    let squares = ordered_sum(summation, group.iter().map(|v| v * v));
    1.0 / (squares / group.len() as f32 + eps).sqrt()
}

/// Each `group`-wide chunk normalised on its own: `(x * inv_rms) * (1 + w)`.
pub(super) fn rms_norm(
    x: &[f32],
    weight: &[f32],
    group: usize,
    eps: f32,
    rounding: Rounding,
    summation: Summation,
) -> Vec<f32> {
    let mut out = Vec::with_capacity(x.len());
    for (chunk, w) in x.chunks(group).zip(weight.chunks(group)) {
        let inv = inv_rms(chunk, eps, summation);
        for (v, w) in chunk.iter().zip(w) {
            out.push(rounding.r(v * inv * (1.0 + w)));
        }
    }
    out
}

/// `x * (sum(x^2) + eps)^-1/2`, no rounding.
pub(super) fn l2_norm(x: &[f32], eps: f32) -> Vec<f32> {
    let squares: Vec<f32> = x.iter().map(|v| v * v).collect();
    let inv = 1.0 / (sum(&squares) + eps).sqrt();
    x.iter().map(|v| v * inv).collect()
}

/// One head: `r(w * r(x * inv_rms))` with a plain weight, then `r(that *
/// sigmoid(z))` with the sigmoid in F32.
pub(super) fn gated_rms_norm(
    x: &[f32],
    weight: &[f32],
    z: &[f32],
    eps: f32,
    rounding: Rounding,
) -> Vec<f32> {
    let inv = inv_rms(x, eps, Summation::Sequential);
    x.iter()
        .zip(weight)
        .zip(z)
        .map(|((v, w), z)| {
            let normed = rounding.r(v * inv);
            let scaled = rounding.r(w * normed);
            rounding.r(scaled * sigmoid(*z))
        })
        .collect()
}

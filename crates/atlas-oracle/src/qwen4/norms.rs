//! Normalisation variants. Statistics are f32 sums (left to right) divided
//! by the group width; `rsqrt` is `1 / sqrt`.
use super::math::{Precision, Summation, ordered_sum, sigmoid, sum};

fn inv_rms(group: &[f32], eps: f32, order: Summation) -> f32 {
    let squares: Vec<f32> = group.iter().map(|v| v * v).collect();
    1.0 / (ordered_sum(&squares, order) / group.len() as f32 + eps).sqrt()
}

/// `Qwen4MoeTextRMSNorm`: every `group`-wide chunk is normalised on its own,
/// `out = rb((x * inv_rms) * (1 + w))`.
pub fn rms_norm(x: &[f32], weight: &[f32], group: usize, eps: f32, mode: Precision) -> Vec<f32> {
    rms_norm_ordered(x, weight, group, eps, mode, Summation::Sequential)
}

/// `rms_norm` with the sum of squares added in the given order.
pub fn rms_norm_ordered(
    x: &[f32],
    weight: &[f32],
    group: usize,
    eps: f32,
    mode: Precision,
    order: Summation,
) -> Vec<f32> {
    assert_eq!(x.len(), weight.len(), "norm weight width");
    assert_eq!(x.len() % group, 0, "norm group width");
    let mut out = Vec::with_capacity(x.len());
    for (chunk, w) in x.chunks(group).zip(weight.chunks(group)) {
        let inv = inv_rms(chunk, eps, order);
        for (v, w) in chunk.iter().zip(w) {
            out.push(mode.r(v * inv * (1.0 + w)));
        }
    }
    out
}

/// `l2norm` of the GDN q/k: `x * rsqrt(sum(x^2) + eps)`, eps inside the root.
pub fn l2_norm(x: &[f32], eps: f32) -> Vec<f32> {
    let squares: Vec<f32> = x.iter().map(|v| v * v).collect();
    let inv = 1.0 / (sum(&squares) + eps).sqrt();
    x.iter().map(|v| v * inv).collect()
}

/// `Qwen4MoeTextRMSNormGated` for one head: plain weight (no `1 +`),
/// `rb(w * rb(x * inv_rms))`, then `rb(that * sigmoid(z))` with the sigmoid
/// kept in f32.
pub fn gated_rms_norm(x: &[f32], weight: &[f32], z: &[f32], eps: f32, mode: Precision) -> Vec<f32> {
    let inv = inv_rms(x, eps, Summation::Sequential);
    x.iter()
        .zip(weight)
        .zip(z)
        .map(|((v, w), z)| {
            let normed = mode.r(v * inv);
            let scaled = mode.r(w * normed);
            mode.r(scaled * sigmoid(*z))
        })
        .collect()
}

use super::{Rounding, silu};

pub(crate) fn glu(gate: &[f32], up: &[f32], rounding: Rounding) -> Vec<f32> {
    gate.iter()
        .zip(up)
        .map(|(g, u)| rounding.r(rounding.r(silu(*g)) * u))
        .collect()
}

/// `acc = r(acc + r(contribution * weight))`.
pub(crate) fn weighted_accumulate(
    acc: &[f32],
    contribution: &[f32],
    weight: f32,
    rounding: Rounding,
) -> Vec<f32> {
    acc.iter()
        .zip(contribution)
        .map(|(a, c)| rounding.r(a + rounding.r(c * weight)))
        .collect()
}

/// `r(base + r(r(sigmoid(logit)) * gated))`.
pub(crate) fn gated_add(base: &[f32], gated: &[f32], logit: f32, rounding: Rounding) -> Vec<f32> {
    let gate = rounding.r(super::sigmoid(logit));
    base.iter()
        .zip(gated)
        .map(|(b, g)| rounding.r(b + rounding.r(gate * g)))
        .collect()
}

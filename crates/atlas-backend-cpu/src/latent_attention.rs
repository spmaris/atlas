use crate::hyper_connection::{dot_blocked, rsqrt};
use crate::quantization::bf16_round;
use atlas_backend::{SinkAttentionGeometry, TailRotaryGeometry, UnweightedRmsGeometry};

/// `y = x * rsqrt(mean(x^2) + epsilon)` per row, `x^2` summed in 128-blocks.
pub(crate) fn reference_unweighted_rms(g: UnweightedRmsGeometry, x: &[f32]) -> Vec<f32> {
    let features = g.features() as usize;
    let mut out = Vec::with_capacity(x.len());
    for row in x.chunks(features) {
        if g.bf16_rounding() {
            // Each torch operation rounds its output to BF16: square, mean (F32
            // accumulation in 128-blocks), `+ eps`, rsqrt, product.
            let squares: Vec<f32> = row.iter().map(|v| bf16_round(v * v)).collect();
            let ones = vec![1.0_f32; features];
            let mean = bf16_round(dot_blocked(&squares, &ones) / features as f32);
            let shifted = bf16_round(mean + g.epsilon());
            let scale = bf16_round(rsqrt(shifted));
            out.extend(row.iter().map(|value| bf16_round(value * scale)));
        } else {
            let mean = dot_blocked(row, row) / features as f32;
            let scale = rsqrt(mean + g.epsilon());
            out.extend(row.iter().map(|value| value * scale));
        }
    }
    out
}

pub(crate) fn reference_tail_rotary(g: &TailRotaryGeometry, x: &[f32]) -> Vec<f32> {
    let width = g.width() as usize;
    let tail_start = width - g.rotary_dimensions() as usize;
    let mut out = x.to_vec();
    for row in out.chunks_mut(width) {
        let tail = &mut row[tail_start..];
        for (pair, inverse_frequency) in g.frequencies().iter().enumerate() {
            let theta = g.position() as f32 * inverse_frequency;
            let cos = theta.cos();
            let sin = if g.inverse() {
                -theta.sin()
            } else {
                theta.sin()
            };
            let (a, b) = (tail[2 * pair], tail[2 * pair + 1]);
            tail[2 * pair] = a * cos - b * sin;
            tail[2 * pair + 1] = a * sin + b * cos;
        }
    }
    out
}

/// Sink attention per head: scores, a maximum with `f32::max` (a NaN score is
/// ignored by the maximum and then poisons the denominator), exponentials,
/// an ordered denominator, the ordered weighted sum of the key rows, the
/// unscaled sink term and one division. `sinks` are decoded to `f32`.
pub(crate) fn reference_sink_attention(
    g: SinkAttentionGeometry,
    query: &[f32],
    keys: &[f32],
    sinks: &[f32],
) -> Vec<f32> {
    let head_dim = g.head_dimension() as usize;
    let rows: Vec<&[f32]> = keys.chunks(head_dim).collect();
    let mut out = Vec::with_capacity(query.len());
    for (head, q) in query.chunks(head_dim).enumerate() {
        let scores: Vec<f32> = rows.iter().map(|k| dot_blocked(q, k) * g.scale()).collect();
        let max = scores.iter().fold(f32::NEG_INFINITY, |acc, s| acc.max(*s));
        let probabilities: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
        let mut denominator = 0.0_f32;
        for p in &probabilities {
            denominator += p;
        }
        let mut accumulator = vec![0.0_f32; head_dim];
        for (p, key) in probabilities.iter().zip(rows.iter()) {
            let p = if g.bf16_rounding() {
                bf16_round(*p)
            } else {
                *p
            };
            for (slot, value) in accumulator.iter_mut().zip(key.iter()) {
                *slot += p * value;
            }
        }
        denominator += (sinks[head] - max).exp();
        out.extend(accumulator.into_iter().map(|value| {
            let result = value / denominator;
            if g.bf16_rounding() {
                bf16_round(result)
            } else {
                result
            }
        }));
    }
    out
}

use crate::hyper_connection::{dot_blocked, rsqrt};

/// Smallest magnitude under the square root of the gate.
const GATE_FLOOR: f32 = 1e-6;

/// `streams` plus the gated value. `projected` holds one key per stream, then
/// the value; `weights` are the query and the key weights.
pub(crate) fn reference_engram_gate(
    hidden: usize,
    epsilon: f32,
    streams: &[f32],
    projected: &[f32],
    weights: (&[f32], &[f32]),
) -> Vec<f32> {
    let (keys, value) = projected.split_at(streams.len());
    let inverse_rms = |row: &[f32]| rsqrt(dot_blocked(row, row) / hidden as f32 + epsilon);
    let width_scale = (hidden as f64).powf(-0.5) as f32;
    let mut out = Vec::with_capacity(streams.len());
    let rows = streams
        .chunks(hidden)
        .zip(keys.chunks(hidden))
        .zip(weights.0.chunks(hidden).zip(weights.1.chunks(hidden)));
    for ((stream, key), (query_weight, key_weight)) in rows {
        let weighted: Vec<f32> = stream
            .iter()
            .zip(query_weight.iter().zip(key_weight))
            .map(|(x, (q, k))| x * (q * k))
            .collect();
        let norm = inverse_rms(stream) * inverse_rms(key);
        let score = dot_blocked(&weighted, key) * norm * width_scale;
        let root = score.abs().max(GATE_FLOOR).sqrt().copysign(score);
        let gate = 1.0 / (1.0 + (-root).exp());
        out.extend(stream.iter().zip(value).map(|(x, v)| x + gate * v));
    }
    out
}

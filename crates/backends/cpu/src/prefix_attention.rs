use atlas_backend::PrefixAttentionGeometry;

/// `heads * head_dimension` values; the weighted sum starts from the first
/// term, not from zero, so one key reproduces the single-token operation bit
/// for bit.
pub(crate) fn reference_prefix_attention(
    g: PrefixAttentionGeometry,
    query: &[f32],
    keys: &[f32],
    values: &[f32],
) -> Vec<f32> {
    let head_dim = g.head_dimension() as usize;
    let row_len = g.heads() as usize * head_dim;
    let key_count = g.keys() as usize;
    let divisor = (head_dim as f32).sqrt();
    let mut out = Vec::with_capacity(row_len);
    for head in 0..g.heads() as usize {
        let q = &query[head * head_dim..(head + 1) * head_dim];
        let mut scores = Vec::with_capacity(key_count);
        for j in 0..key_count {
            let k = &keys[j * row_len + head * head_dim..j * row_len + (head + 1) * head_dim];
            let mut score = 0_f32;
            for c in 0..head_dim {
                score += q[c] * k[c];
            }
            scores.push(score / divisor);
        }
        let mut maximum = scores[0];
        for score in &scores {
            if *score > maximum {
                maximum = *score;
            }
        }
        let numerators: Vec<f32> = scores.iter().map(|s| (s - maximum).exp()).collect();
        let mut denominator = numerators[0];
        for numerator in &numerators[1..] {
            denominator += numerator;
        }
        let weights: Vec<f32> = numerators.iter().map(|n| n / denominator).collect();
        let first = &values[head * head_dim..(head + 1) * head_dim];
        let mut accumulator: Vec<f32> = first.iter().map(|v| weights[0] * v).collect();
        for j in 1..key_count {
            let v = &values[j * row_len + head * head_dim..j * row_len + (head + 1) * head_dim];
            for c in 0..head_dim {
                accumulator[c] += weights[j] * v[c];
            }
        }
        out.extend(accumulator);
    }
    out
}

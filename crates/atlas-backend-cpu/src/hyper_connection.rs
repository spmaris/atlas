use atlas_backend::{HyperConnectionGeometry, StreamCollapseGeometry};

pub(crate) const DOT_BLOCK: usize = 128;

/// `rsqrt` as `1 / sqrt`, matching the independent oracle exactly.
pub(crate) fn rsqrt(x: f32) -> f32 {
    1.0 / x.sqrt()
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Sequential partial sums inside each `DOT_BLOCK`-element block, then the
/// block partials added in ascending order. Plain multiply then add.
pub(crate) fn dot_blocked(a: &[f32], b: &[f32]) -> f32 {
    let mut total = 0.0_f32;
    for (chunk_a, chunk_b) in a.chunks(DOT_BLOCK).zip(b.chunks(DOT_BLOCK)) {
        let mut partial = 0.0_f32;
        for (x, y) in chunk_a.iter().zip(chunk_b.iter()) {
            partial += x * y;
        }
        total += partial;
    }
    total
}

/// `rsqrt(mean(x^2) + norm_eps)` over the flattened streams.
fn norm_factor(streams: &[f32], norm_eps: f32) -> f32 {
    let mean_square = dot_blocked(streams, streams) / streams.len() as f32;
    rsqrt(mean_square + norm_eps)
}

/// `y[d] = sum_h weights[h] * streams[h][d]`, summed in ascending `h`.
fn ordered_stream_sum(weights: &[f32], streams: &[f32], hidden: usize) -> Vec<f32> {
    let mut y = vec![0.0_f32; hidden];
    for (d, slot) in y.iter_mut().enumerate() {
        let mut sum = 0.0_f32;
        for (h, weight) in weights.iter().enumerate() {
            sum += weight * streams[h * hidden + d];
        }
        *slot = sum;
    }
    y
}

fn normalise_columns(comb: &mut [f32], streams: usize, eps: f32) {
    for k in 0..streams {
        let mut column_sum = 0.0_f32;
        for j in 0..streams {
            column_sum += comb[j * streams + k];
        }
        for j in 0..streams {
            comb[j * streams + k] /= column_sum + eps;
        }
    }
}

pub(crate) fn reference_coefficients(
    g: HyperConnectionGeometry,
    streams: &[f32],
    hc_fn: &[f32],
    base: &[f32],
    scale: &[f32],
) -> Vec<f32> {
    let count = g.streams() as usize;
    let flat = g.stream_features() as usize;
    let factor = norm_factor(streams, g.norm_eps());
    let mixes: Vec<f32> = (0..g.mix_features() as usize)
        .map(|row| dot_blocked(&hc_fn[row * flat..(row + 1) * flat], streams) * factor)
        .collect();
    let eps = g.hc_eps();
    let mut coefficients = vec![0.0_f32; g.coefficient_features() as usize];
    for j in 0..count {
        coefficients[j] = sigmoid(mixes[j] * scale[0] + base[j]) + eps;
        coefficients[count + j] = 2.0 * sigmoid(mixes[j + count] * scale[1] + base[j + count]);
    }
    let comb = &mut coefficients[2 * count..];
    for j in 0..count {
        for k in 0..count {
            let index = j * count + k + 2 * count;
            comb[j * count + k] = mixes[index] * scale[2] + base[index];
        }
    }
    for j in 0..count {
        let row = &mut comb[j * count..(j + 1) * count];
        let row_max = row.iter().fold(f32::NEG_INFINITY, |acc, v| acc.max(*v));
        for value in row.iter_mut() {
            *value = (*value - row_max).exp();
        }
        let mut row_sum = 0.0_f32;
        for value in row.iter() {
            row_sum += *value;
        }
        for value in row.iter_mut() {
            *value = *value / row_sum + eps;
        }
    }
    normalise_columns(comb, count, eps);
    for _ in 1..g.sinkhorn_iterations() {
        for j in 0..count {
            let row = &mut comb[j * count..(j + 1) * count];
            let mut row_sum = 0.0_f32;
            for value in row.iter() {
                row_sum += *value;
            }
            for value in row.iter_mut() {
                *value /= row_sum + eps;
            }
        }
        normalise_columns(comb, count, eps);
    }
    coefficients
}

pub(crate) fn reference_mix(
    g: HyperConnectionGeometry,
    streams: &[f32],
    coefficients: &[f32],
) -> Vec<f32> {
    let count = g.streams() as usize;
    ordered_stream_sum(&coefficients[..count], streams, g.hidden() as usize)
}

/// `hc_post`: `new[k][d] = post[k] * x[d] + sum_j comb[j][k] * old[j][d]`,
/// the sum over `j` ascending and formed before the `post` term is added.
pub(crate) fn reference_post(
    g: HyperConnectionGeometry,
    sublayer: &[f32],
    residual: &[f32],
    coefficients: &[f32],
) -> Vec<f32> {
    let count = g.streams() as usize;
    let hidden = g.hidden() as usize;
    let post = &coefficients[count..2 * count];
    let comb = &coefficients[2 * count..];
    let mut out = vec![0.0_f32; count * hidden];
    for k in 0..count {
        for d in 0..hidden {
            let mut sum = 0.0_f32;
            for j in 0..count {
                sum += comb[j * count + k] * residual[j * hidden + d];
            }
            out[k * hidden + d] = post[k] * sublayer[d] + sum;
        }
    }
    out
}

/// `hc_head`: `pre[h] = sigmoid(mix[h] * factor * scale[0] + base[h]) + hc_eps`
/// (the norm factor applies inside the sigmoid argument), then the ordered sum.
pub(crate) fn reference_head(
    g: StreamCollapseGeometry,
    streams: &[f32],
    hc_fn: &[f32],
    base: &[f32],
    scale: &[f32],
) -> Vec<f32> {
    let count = g.streams() as usize;
    let flat = g.stream_features() as usize;
    let factor = norm_factor(streams, g.norm_eps());
    let pre: Vec<f32> = (0..count)
        .map(|h| {
            let mix = dot_blocked(&hc_fn[h * flat..(h + 1) * flat], streams);
            sigmoid(mix * factor * scale[0] + base[h]) + g.hc_eps()
        })
        .collect();
    ordered_stream_sum(&pre, streams, g.hidden() as usize)
}

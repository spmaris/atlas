use super::norm::rms_norm;
use atlas_core::Summation;

use super::{Rounding, Weights, matvec, sigmoid, silu, sum};

#[derive(Clone, Copy)]
pub(crate) struct NgramDims {
    pub streams: usize,
    pub hidden: usize,
    pub embed_dim: usize,
    pub conv_kernel: usize,
    pub dilation: usize,
    pub epsilon: f32,
}

pub(crate) struct NgramParams<'a> {
    pub key: Weights<'a>,
    pub value: Weights<'a>,
    pub norm_key: &'a [f32],
    pub norm_query: &'a [f32],
    pub norm_conv: &'a [f32],
    pub conv: &'a [f32],
}

/// Signed square-root gate of one stream: `r(sum r(k*q))`, `r(/ sqrt(hidden))`,
/// then `sign(g) * r(sqrt(r(max(|g|, 1e-6))))`.
fn signed_sqrt_gate(key: &[f32], query: &[f32], hidden: usize, r: Rounding) -> f32 {
    let products: Vec<f32> = key.iter().zip(query).map(|(k, q)| r.r(k * q)).collect();
    let g = r.r(sum(&products));
    let g = r.r(g / (hidden as f64).sqrt() as f32);
    let magnitude = r.r(r.r(g.abs().max(1e-6)).sqrt());
    if g == 0.0 { 0.0 } else { magnitude.copysign(g) }
}

/// Dilated causal conv: tap `k` reads the input `dilation * k` rows back from
/// the oldest retained row; the newest row is `x`.
fn dilated_conv(conv: &[f32], hist: &[f32], x: &[f32], d: NgramDims, r: Rounding) -> Vec<f32> {
    let width = x.len();
    let rows = hist.len() / width;
    (0..width)
        .map(|c| {
            let mut acc = 0.0_f32;
            for k in 0..d.conv_kernel {
                let row = d.dilation * k;
                let input = if row < rows {
                    hist[row * width + c]
                } else {
                    x[c]
                };
                acc += conv[c * d.conv_kernel + k] * input;
            }
            r.r(silu(r.r(acc)))
        })
        .collect()
}

/// N-gram embedding output `[streams * hidden]` for the gathered `rows`.
/// `history` is shifted by one row and receives the normed gated value.
pub(crate) fn ngram_embedding_token(
    d: NgramDims,
    p: &NgramParams<'_>,
    streams: &[f32],
    rows: &[f32],
    history: &mut [f32],
    r: Rounding,
) -> Vec<f32> {
    let width = d.streams * d.hidden;
    let key = rms_norm(
        &matvec(p.key, 0, width, d.embed_dim, rows, r, Summation::Sequential),
        p.norm_key,
        d.hidden,
        d.epsilon,
        r,
        Summation::Sequential,
    );
    let value = matvec(
        p.value,
        0,
        d.hidden,
        d.embed_dim,
        rows,
        r,
        Summation::Sequential,
    );
    let query = rms_norm(
        streams,
        p.norm_query,
        d.hidden,
        d.epsilon,
        r,
        Summation::Sequential,
    );
    let mut gv = Vec::with_capacity(width);
    for s in 0..d.streams {
        let span = s * d.hidden..(s + 1) * d.hidden;
        let gate = signed_sqrt_gate(&key[span.clone()], &query[span], d.hidden, r);
        let gate = r.r(sigmoid(gate));
        gv.extend(value.iter().map(|v| r.r(gate * v)));
    }
    let gvn = rms_norm(
        &gv,
        p.norm_conv,
        d.hidden,
        d.epsilon,
        r,
        Summation::Sequential,
    );
    let conv = dilated_conv(p.conv, history, &gvn, d, r);
    history.copy_within(width.., 0);
    let tail = history.len() - width;
    history[tail..].copy_from_slice(&gvn);
    gv.iter().zip(&conv).map(|(g, c)| r.r(g + c)).collect()
}

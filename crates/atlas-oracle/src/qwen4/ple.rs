//! Per-layer embedding (PLE): hashed n-gram rows -> key/value projections,
//! a per-stream gate against the un-mixed state, and a dilated causal conv.
//! The result is added to all hyper-connection streams of its layer.
use super::config::Qwen4Config;
use super::math::{Mat, Precision, Summation, sigmoid, silu, sum};
use super::norms::rms_norm;
use super::ple_hash::PleHash;

#[derive(Debug, Clone)]
pub struct PleWeights {
    /// `[stream_width, ple_embed_dim]`.
    pub key_proj: Mat,
    /// `[hidden, ple_embed_dim]`.
    pub value_proj: Mat,
    pub norm_key: Vec<f32>,
    pub norm_query: Vec<f32>,
    pub norm_conv: Vec<f32>,
    /// `[stream_width][kernel]`, tap 0 pairs with the oldest input.
    pub conv: Vec<f32>,
    pub hash: PleHash,
}

#[derive(Debug, Clone)]
pub struct PleState {
    /// Token history with `ngram_size - 1` leading eos.
    pub ids: Vec<u32>,
    /// The last `(kernel - 1) * dilation` conv inputs, oldest first,
    /// `[rows][stream_width]`.
    pub hist: Vec<f32>,
}

impl PleState {
    pub fn new(cfg: &Qwen4Config) -> Self {
        Self {
            ids: vec![cfg.eos; cfg.ngram_size - 1],
            hist: vec![0.0; (cfg.ple_conv_kernel - 1) * cfg.ngram_size * cfg.stream_width()],
        }
    }
}

/// Records `token` and returns the 16 embedding-table rows it selects.
pub fn ple_rows(cfg: &Qwen4Config, w: &PleWeights, st: &mut PleState, token: u32) -> Vec<usize> {
    st.ids.push(token);
    w.hash.rows(cfg, &st.ids)
}

/// Per-stream scalar gate: `rb(sum_j rb(key_j * query_j))`, `rb(/ sqrt(hidden))`,
/// then the signed square root `sign(g) * rb(sqrt(rb(max(|g|, 1e-6))))`.
pub fn signed_sqrt_gate(key: &[f32], query: &[f32], hidden: usize, mode: Precision) -> f32 {
    let products: Vec<f32> = key.iter().zip(query).map(|(k, q)| mode.r(k * q)).collect();
    let g = mode.r(sum(&products));
    let g = mode.r(g / (hidden as f64).sqrt() as f32);
    let magnitude = mode.r((mode.r(g.abs().max(1e-6))).sqrt());
    if g == 0.0 { 0.0 } else { magnitude.copysign(g) }
}

/// Dilated causal depthwise conv + SiLU for one token. `hist` holds the
/// previous inputs; the new input is `x`; taps read `t, t-d, t-2d, ...`.
pub fn dilated_conv(
    conv: &[f32],
    hist: &[f32],
    x: &[f32],
    kernel: usize,
    dilation: usize,
    mode: Precision,
) -> Vec<f32> {
    let width = x.len();
    let row = |r: usize| -> &[f32] {
        if r < hist.len() / width {
            &hist[r * width..(r + 1) * width]
        } else {
            x
        }
    };
    (0..width)
        .map(|c| {
            let mut acc = 0.0_f32;
            for k in 0..kernel {
                acc += conv[c * kernel + k] * row(dilation * k)[c];
            }
            mode.r(silu(mode.r(acc)))
        })
        .collect()
}

/// PLE output for the stream state `h` given the gathered embedding rows.
pub fn ple_apply(
    cfg: &Qwen4Config,
    w: &PleWeights,
    st: &mut PleState,
    h: &[f32],
    emb: &[f32],
    mode: Precision,
) -> Vec<f32> {
    let hidden = cfg.hidden;
    let width = cfg.stream_width();
    let key = rms_norm(
        &w.key_proj.linear(emb, mode, Summation::Sequential),
        &w.norm_key,
        hidden,
        cfg.eps,
        mode,
    );
    let value = w.value_proj.linear(emb, mode, Summation::Sequential);
    let query = rms_norm(h, &w.norm_query, hidden, cfg.eps, mode);
    let mut gv = Vec::with_capacity(width);
    for s in 0..cfg.hc_count {
        let span = s * hidden..(s + 1) * hidden;
        let gate = signed_sqrt_gate(&key[span.clone()], &query[span], hidden, mode);
        let gate = mode.r(sigmoid(gate));
        gv.extend(value.iter().map(|v| mode.r(gate * v)));
    }
    let gvn = rms_norm(&gv, &w.norm_conv, hidden, cfg.eps, mode);
    let dilation = cfg.ngram_size;
    let conv = dilated_conv(&w.conv, &st.hist, &gvn, cfg.ple_conv_kernel, dilation, mode);
    st.hist.copy_within(width.., 0);
    let tail = st.hist.len() - width;
    st.hist[tail..].copy_from_slice(&gvn);
    gv.iter().zip(&conv).map(|(g, c)| mode.r(g + c)).collect()
}

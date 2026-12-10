//! `Qwen4MoeTextGatedResidual`: the 4-stream hyper-connection. There is no
//! stream-to-stream mixing; each stream gets the block output scaled by its
//! own injection scalar.
use super::config::Qwen4Config;
use super::math::{Mat, Precision, Summation, sigmoid, silu};
use super::norms::rms_norm_ordered;

#[derive(Debug, Clone)]
pub struct HyperWeights {
    /// Group-norm weight over the whole bundle (`hc_count * hidden`).
    pub norm: Vec<f32>,
    /// `[hc_lowrank, hc_count * hidden]`.
    pub down: Mat,
    /// `[hc_count * hidden, hc_lowrank]`.
    pub up: Mat,
    /// `[hc_count, hc_count * hidden]`; absent for the final mixer.
    pub inject: Option<Mat>,
}

pub struct HyperMix {
    /// The `hidden`-wide block input.
    pub mixed: Vec<f32>,
    /// One injection scalar per stream (empty for the final mixer).
    pub inject: Vec<f32>,
}

/// Mixing coefficients and injection scalars for the state `h`.
pub fn hyper_mix(
    cfg: &Qwen4Config,
    w: &HyperWeights,
    h: &[f32],
    combine: bool,
    mode: Precision,
    order: Summation,
) -> HyperMix {
    let hc = cfg.hc_count as f32;
    let hn = rms_norm_ordered(h, &w.norm, cfg.hidden, cfg.eps, mode, order);
    let mut d = w.down.linear(&hn, mode, order);
    for v in &mut d {
        *v = mode.r(silu(mode.r(*v / hc)));
    }
    let mut m = w.up.linear(&d, mode, order);
    for v in &mut m {
        *v = mode.r(sigmoid(*v));
    }
    // mean over the streams: left-to-right sum of the stream products / hc.
    let mut mixed = vec![0.0_f32; cfg.hidden];
    for (j, out) in mixed.iter_mut().enumerate() {
        let mut acc = 0.0_f32;
        for s in 0..cfg.hc_count {
            let i = s * cfg.hidden + j;
            acc += mode.r(m[i] * hn[i]);
        }
        *out = mode.r(acc / hc);
    }
    let inject = match (&w.inject, combine) {
        (Some(mat), true) => mat
            .linear(&hn, mode, order)
            .into_iter()
            .map(|v| mode.r(2.0 * mode.r(sigmoid(mode.r(v / hc)))))
            .collect(),
        _ => Vec::new(),
    };
    HyperMix { mixed, inject }
}

/// `h_new = rb(h + rb(out * inject[stream]))` (h is the un-normed input).
pub fn hyper_residual(
    cfg: &Qwen4Config,
    h: &[f32],
    out: &[f32],
    inject: &[f32],
    mode: Precision,
) -> Vec<f32> {
    let mut next = Vec::with_capacity(h.len());
    for s in 0..cfg.hc_count {
        for j in 0..cfg.hidden {
            next.push(mode.r(h[s * cfg.hidden + j] + mode.r(out[j] * inject[s])));
        }
    }
    next
}

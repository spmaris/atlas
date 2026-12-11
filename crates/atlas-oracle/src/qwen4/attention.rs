//! Gated full attention (GQA, partial rotate-half RoPE, per-head sigmoid
//! output gate) over the causal KV cache.
use super::config::Qwen4Config;
use super::math::{Mat, Precision, Summation, dot, exp, sigmoid, sum};
use super::norms::rms_norm;
use super::rope::{apply_rope, cos_sin, inv_freqs};

#[derive(Debug, Clone)]
pub struct AttentionWeights {
    /// `[heads * head_dim * 2, hidden]`; per head the rows are `[q | gate]`.
    pub q_proj: Mat,
    pub k_proj: Mat,
    pub v_proj: Mat,
    pub o_proj: Mat,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
}

/// Keys and values of every cached position, each `[kv_heads][head_dim]`.
#[derive(Debug, Clone, Default)]
pub struct KvCache {
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub len: usize,
}

/// GQA mapping: query head `h` reads kv head `h / (heads / kv_heads)`.
pub fn kv_head_for(h: usize, heads: usize, kv_heads: usize) -> usize {
    h / (heads / kv_heads)
}

/// Splits a `[heads][2 * head_dim]` projection into `(q, gate)`, both
/// flattened head-major.
pub fn split_q_gate(qg: &[f32], heads: usize, head_dim: usize) -> (Vec<f32>, Vec<f32>) {
    let mut q = Vec::with_capacity(heads * head_dim);
    let mut gate = Vec::with_capacity(heads * head_dim);
    for chunk in qg.chunks(2 * head_dim).take(heads) {
        q.extend_from_slice(&chunk[..head_dim]);
        gate.extend_from_slice(&chunk[head_dim..]);
    }
    (q, gate)
}

/// Attention of one query head over `len` cached positions of one kv head:
/// `s = rb(rb(k.q) * scale)`, f32 softmax (max-shifted, sequential sum),
/// `p = rb(e / sum)`, `out = rb(sum_t p_t v_t)` in ascending `t`.
pub fn head_attend(
    cache: &KvCache,
    kv_head: usize,
    kv_heads: usize,
    q: &[f32],
    scale: f32,
    mode: Precision,
) -> Vec<f32> {
    let all: Vec<usize> = (0..cache.len).collect();
    head_attend_keys(cache, &all, kv_head, kv_heads, q, scale, mode)
}

/// Masked keys give exact zeros in the eager softmax and sum, so skipping them is bit-equal.
pub fn head_attend_keys(
    cache: &KvCache,
    keys: &[usize],
    kv_head: usize,
    kv_heads: usize,
    q: &[f32],
    scale: f32,
    mode: Precision,
) -> Vec<f32> {
    let hd = q.len();
    let at = |t: usize| (t * kv_heads + kv_head) * hd;
    let mut scores: Vec<f32> = keys
        .iter()
        .map(|&t| mode.r(mode.r(dot(&cache.k[at(t)..at(t) + hd], q)) * scale))
        .collect();
    let max = scores.iter().fold(f32::NEG_INFINITY, |m, s| m.max(*s));
    for s in &mut scores {
        *s = exp(*s - max);
    }
    let total = sum(&scores);
    for s in &mut scores {
        *s = mode.r(*s / total);
    }
    (0..hd)
        .map(|j| {
            let mut acc = 0.0_f32;
            for (&t, p) in keys.iter().zip(&scores) {
                acc += p * cache.v[at(t) + j];
            }
            mode.r(acc)
        })
        .collect()
}

pub fn attention_step(
    cfg: &Qwen4Config,
    w: &AttentionWeights,
    cache: &mut KvCache,
    x: &[f32],
    position: usize,
    mode: Precision,
    order: Summation,
) -> Vec<f32> {
    attention_step_keys(cfg, w, cache, x, position, None, mode, order)
}

#[allow(clippy::too_many_arguments)]
pub fn attention_step_keys(
    cfg: &Qwen4Config,
    w: &AttentionWeights,
    cache: &mut KvCache,
    x: &[f32],
    position: usize,
    visible: Option<&[usize]>,
    mode: Precision,
    order: Summation,
) -> Vec<f32> {
    let (nh, nkv, hd) = (cfg.heads, cfg.kv_heads, cfg.head_dim);
    let qg = w.q_proj.linear(x, mode, order);
    let (q, gate) = split_q_gate(&qg, nh, hd);
    let mut q = rms_norm(&q, &repeat(&w.q_norm, nh), hd, cfg.eps, mode);
    let k_raw = w.k_proj.linear(x, mode, order);
    let mut k = rms_norm(&k_raw, &repeat(&w.k_norm, nkv), hd, cfg.eps, mode);
    let v = w.v_proj.linear(x, mode, order);
    let inv = inv_freqs(cfg.rope_theta, cfg.rotary_dim);
    let (cos, sin) = cos_sin(&inv, position, mode);
    for head in q.chunks_mut(hd).chain(k.chunks_mut(hd)) {
        apply_rope(head, &cos, &sin, mode);
    }
    cache.k.extend_from_slice(&k);
    cache.v.extend_from_slice(&v);
    cache.len += 1;
    let scale = (hd as f64).powf(-0.5) as f32;
    let all: Vec<usize>;
    let keys = match visible {
        Some(keys) => keys,
        None => {
            all = (0..cache.len).collect();
            &all
        }
    };
    let mut out = Vec::with_capacity(nh * hd);
    for h in 0..nh {
        out.extend(head_attend_keys(
            cache,
            keys,
            kv_head_for(h, nh, nkv),
            nkv,
            &q[h * hd..(h + 1) * hd],
            scale,
            mode,
        ));
    }
    for (o, g) in out.iter_mut().zip(&gate) {
        *o = mode.r(*o * mode.r(sigmoid(*g)));
    }
    w.o_proj.linear(&out, mode, order)
}

fn repeat(w: &[f32], times: usize) -> Vec<f32> {
    w.iter().cycle().take(w.len() * times).copied().collect()
}

//! Gated DeltaNet decode step (one token). The recurrence state `S` is f32 per
//! value head, laid out `[key_dim][value_dim]`, and is never rounded.
use super::config::Qwen4Config;
use super::math::{Mat, Precision, Summation, exp, sigmoid, silu, softplus};
use super::norms::{gated_rms_norm, l2_norm};

#[derive(Debug, Clone)]
pub struct GdnWeights {
    pub in_proj_qkv: Mat,
    pub in_proj_z: Mat,
    pub in_proj_b: Mat,
    pub in_proj_a: Mat,
    /// `[conv_dim][kernel]`, tap 0 pairs with the oldest input.
    pub conv: Vec<f32>,
    pub a_log: Vec<f32>,
    pub dt_bias: Vec<f32>,
    pub norm: Vec<f32>,
    pub out_proj: Mat,
}

#[derive(Debug, Clone)]
pub struct GdnState {
    /// The last `kernel - 1` pre-conv inputs, `[conv_dim][kernel - 1]`.
    pub conv: Vec<f32>,
    /// `[value_heads][key_dim][value_dim]`.
    pub s: Vec<f32>,
}

impl GdnState {
    pub fn new(cfg: &Qwen4Config) -> Self {
        Self {
            conv: vec![0.0; cfg.gdn_conv_dim() * (cfg.gdn_conv_kernel - 1)],
            s: vec![0.0; cfg.gdn_value_heads * cfg.gdn_key_dim * cfg.gdn_value_dim],
        }
    }
}

/// Causal depthwise conv + SiLU for one token; updates the tail.
pub fn conv_step(
    conv_w: &[f32],
    tail: &mut [f32],
    input: &[f32],
    kernel: usize,
    mode: Precision,
) -> Vec<f32> {
    let keep = kernel - 1;
    let mut out = Vec::with_capacity(input.len());
    for (c, x) in input.iter().enumerate() {
        let taps = &mut tail[c * keep..(c + 1) * keep];
        let w = &conv_w[c * kernel..(c + 1) * kernel];
        let mut acc = 0.0_f32;
        for k in 0..keep {
            acc += taps[k] * w[k];
        }
        acc += x * w[keep];
        out.push(mode.r(silu(mode.r(acc))));
        taps.copy_within(1.., 0);
        taps[keep - 1] = *x;
    }
    out
}

/// One delta-rule update of a single value head. `s` is `[key][value]`.
/// `S *= exp(g); kv = S^T k; delta = (v - kv) * beta; S += k delta^T;
/// out = S^T q`. Returns the unrounded output (callers round it).
pub fn delta_step(s: &mut [f32], q: &[f32], k: &[f32], v: &[f32], g: f32, beta: f32) -> Vec<f32> {
    let dv = v.len();
    let decay = exp(g);
    for x in s.iter_mut() {
        *x *= decay;
    }
    let mut delta = vec![0.0_f32; dv];
    for (j, d) in delta.iter_mut().enumerate() {
        let mut kv = 0.0_f32;
        for (i, ki) in k.iter().enumerate() {
            kv += s[i * dv + j] * ki;
        }
        *d = (v[j] - kv) * beta;
    }
    for (i, ki) in k.iter().enumerate() {
        for (j, d) in delta.iter().enumerate() {
            s[i * dv + j] += ki * d;
        }
    }
    let mut out = vec![0.0_f32; dv];
    for (j, o) in out.iter_mut().enumerate() {
        let mut acc = 0.0_f32;
        for (i, qi) in q.iter().enumerate() {
            acc += s[i * dv + j] * qi;
        }
        *o = acc;
    }
    out
}

pub fn gdn_step(
    cfg: &Qwen4Config,
    w: &GdnWeights,
    st: &mut GdnState,
    x: &[f32],
    mode: Precision,
    order: Summation,
) -> Vec<f32> {
    let (nk, nv, dk, dv) = (
        cfg.gdn_key_heads,
        cfg.gdn_value_heads,
        cfg.gdn_key_dim,
        cfg.gdn_value_dim,
    );
    let qkv = w.in_proj_qkv.linear(x, mode, order);
    let z = w.in_proj_z.linear(x, mode, order);
    let b = w.in_proj_b.linear(x, mode, order);
    let a = w.in_proj_a.linear(x, mode, order);
    let act = conv_step(&w.conv, &mut st.conv, &qkv, cfg.gdn_conv_kernel, mode);
    let (q_all, rest) = act.split_at(nk * dk);
    let (k_all, v_all) = rest.split_at(nk * dk);
    let rep = nv / nk;
    let q_scale = (dk as f64).powf(-0.5) as f32;
    let mut gated = Vec::with_capacity(nv * dv);
    for h in 0..nv {
        let kh = h / rep; // repeat_interleave: value head h uses key head h / rep
        let beta = mode.r(sigmoid(b[h]));
        let g = -exp(w.a_log[h]) * softplus(a[h] + w.dt_bias[h]);
        let q: Vec<f32> = l2_norm(&q_all[kh * dk..(kh + 1) * dk], 1e-6)
            .into_iter()
            .map(|v| v * q_scale)
            .collect();
        let k = l2_norm(&k_all[kh * dk..(kh + 1) * dk], 1e-6);
        let s = &mut st.s[h * dk * dv..(h + 1) * dk * dv];
        let mut out = delta_step(s, &q, &k, &v_all[h * dv..(h + 1) * dv], g, beta);
        mode.round_all(&mut out);
        gated.extend(gated_rms_norm(
            &out,
            &w.norm,
            &z[h * dv..(h + 1) * dv],
            cfg.eps,
            mode,
        ));
    }
    w.out_proj.linear(&gated, mode, order)
}

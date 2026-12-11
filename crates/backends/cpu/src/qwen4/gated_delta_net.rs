use super::norm::{gated_rms_norm, l2_norm};
use super::{Rounding, exp, ln_1p, sigmoid, silu};

#[derive(Clone, Copy)]
pub(crate) struct GdnDims {
    pub key_heads: usize,
    pub value_heads: usize,
    pub key_dim: usize,
    pub value_dim: usize,
    pub conv_kernel: usize,
    pub l2_epsilon: f32,
    pub norm_epsilon: f32,
}

/// Projection activations and small parameters of one token.
pub(crate) struct GdnParams<'a> {
    pub qkv: &'a [f32],
    pub z: &'a [f32],
    pub beta: &'a [f32],
    pub alpha: &'a [f32],
    pub conv: &'a [f32],
    pub a_log: &'a [f32],
    pub dt_bias: &'a [f32],
    pub norm: &'a [f32],
}

pub(crate) struct GdnState<'a> {
    pub conv: &'a mut [f32],
    pub recurrent: &'a mut [f32],
}

fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { ln_1p(exp(x)) }
}

/// Causal depthwise conv + SiLU of one token; shifts the tail.
fn conv_step(
    conv: &[f32],
    tail: &mut [f32],
    input: &[f32],
    kernel: usize,
    r: Rounding,
) -> Vec<f32> {
    let keep = kernel - 1;
    let mut out = Vec::with_capacity(input.len());
    for (c, x) in input.iter().enumerate() {
        let taps = &mut tail[c * keep..(c + 1) * keep];
        let w = &conv[c * kernel..(c + 1) * kernel];
        let mut acc = 0.0_f32;
        for (tap, weight) in taps.iter().zip(w) {
            acc += tap * weight;
        }
        acc += x * w[keep];
        out.push(r.r(silu(r.r(acc))));
        taps.copy_within(1.., 0);
        taps[keep - 1] = *x;
    }
    out
}

/// `S *= exp(g); delta = (v - S^T k) * beta; S += k delta^T; out = S^T q`.
fn delta_step(s: &mut [f32], q: &[f32], k: &[f32], v: &[f32], g: f32, beta: f32) -> Vec<f32> {
    let dv = v.len();
    let decay = exp(g);
    for x in s.iter_mut() {
        *x *= decay;
    }
    let delta: Vec<f32> = (0..dv)
        .map(|j| {
            let mut kv = 0.0_f32;
            for (i, ki) in k.iter().enumerate() {
                kv += s[i * dv + j] * ki;
            }
            (v[j] - kv) * beta
        })
        .collect();
    for (i, ki) in k.iter().enumerate() {
        for (j, d) in delta.iter().enumerate() {
            s[i * dv + j] += ki * d;
        }
    }
    (0..dv)
        .map(|j| {
            let mut acc = 0.0_f32;
            for (i, qi) in q.iter().enumerate() {
                acc += s[i * dv + j] * qi;
            }
            acc
        })
        .collect()
}

/// Gated head outputs `[value_heads * value_dim]` of one token.
pub(crate) fn gated_delta_net_token(
    d: GdnDims,
    p: &GdnParams<'_>,
    state: GdnState<'_>,
    r: Rounding,
) -> Vec<f32> {
    let activated = conv_step(p.conv, state.conv, p.qkv, d.conv_kernel, r);
    let key_width = d.key_heads * d.key_dim;
    let (q_all, rest) = activated.split_at(key_width);
    let (k_all, v_all) = rest.split_at(key_width);
    let repeat = d.value_heads / d.key_heads;
    let q_scale = (d.key_dim as f64).powf(-0.5) as f32;
    let mut gated = Vec::with_capacity(d.value_heads * d.value_dim);
    for h in 0..d.value_heads {
        let kh = h / repeat;
        let beta = r.r(sigmoid(p.beta[h]));
        let g = -exp(p.a_log[h]) * softplus(p.alpha[h] + p.dt_bias[h]);
        let q: Vec<f32> = l2_norm(&q_all[kh * d.key_dim..(kh + 1) * d.key_dim], d.l2_epsilon)
            .into_iter()
            .map(|v| v * q_scale)
            .collect();
        let k = l2_norm(&k_all[kh * d.key_dim..(kh + 1) * d.key_dim], d.l2_epsilon);
        let s =
            &mut state.recurrent[h * d.key_dim * d.value_dim..(h + 1) * d.key_dim * d.value_dim];
        let mut out = delta_step(
            s,
            &q,
            &k,
            &v_all[h * d.value_dim..(h + 1) * d.value_dim],
            g,
            beta,
        );
        for v in &mut out {
            *v = r.r(*v);
        }
        gated.extend(gated_rms_norm(
            &out,
            p.norm,
            &p.z[h * d.value_dim..(h + 1) * d.value_dim],
            d.norm_epsilon,
            r,
        ));
    }
    gated
}

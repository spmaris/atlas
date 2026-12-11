use atlas_core::Summation;

use super::norm::rms_norm;
use super::{Rounding, cos, exp, powf, sigmoid, sin, sum};

#[derive(Clone, Copy)]
pub(crate) struct AttentionDims {
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub epsilon: f32,
    pub rope_base: f32,
}

/// `(cos, sin)` of `position`, each `rotary_dim` wide (`cat(freqs, freqs)`).
pub(super) fn cos_sin(
    base: f32,
    rotary_dim: usize,
    position: usize,
    r: Rounding,
) -> (Vec<f32>, Vec<f32>) {
    let angles: Vec<f32> = (0..rotary_dim / 2)
        .map(|i| {
            let inv = 1.0 / powf(base, (2 * i) as f32 / rotary_dim as f32);
            position as f32 * inv
        })
        .collect();
    let table = |f: fn(f32) -> f32| -> Vec<f32> {
        angles
            .iter()
            .chain(angles.iter())
            .map(|a| r.r(f(*a)))
            .collect()
    };
    (table(cos), table(sin))
}

/// Rotate-half on the first `cos.len()` dims; the rest stay untouched.
pub(super) fn apply_rope(x: &mut [f32], cos: &[f32], sin: &[f32], r: Rounding) {
    let rotary = cos.len();
    let half = rotary / 2;
    let src: Vec<f32> = x[..rotary].to_vec();
    for i in 0..rotary {
        let rotated = if i < half {
            -src[i + half]
        } else {
            src[i - half]
        };
        x[i] = r.r(r.r(src[i] * cos[i]) + r.r(rotated * sin[i]));
    }
}

pub(super) fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = 0.0_f32;
    for (x, y) in a.iter().zip(b) {
        acc += x * y;
    }
    acc
}

fn attend_head(
    keys: &[f32],
    values: &[f32],
    kv_heads: usize,
    kv_head: usize,
    positions: &[usize],
    q: &[f32],
    r: Rounding,
) -> Vec<f32> {
    let hd = q.len();
    let at = |t: usize| (t * kv_heads + kv_head) * hd;
    let scale = (hd as f64).powf(-0.5) as f32;
    let mut scores: Vec<f32> = positions
        .iter()
        .map(|&t| r.r(r.r(dot(&keys[at(t)..at(t) + hd], q)) * scale))
        .collect();
    let max = scores.iter().fold(f32::NEG_INFINITY, |m, s| m.max(*s));
    for s in &mut scores {
        *s = exp(*s - max);
    }
    let total = sum(&scores);
    for s in &mut scores {
        *s = r.r(*s / total);
    }
    (0..hd)
        .map(|j| {
            let mut acc = 0.0_f32;
            for (&t, p) in positions.iter().zip(&scores) {
                acc += p * values[at(t) + j];
            }
            r.r(acc)
        })
        .collect()
}

/// Gated attention output `[heads * head_dim]` of the token at `position`.
#[allow(
    clippy::too_many_arguments,
    reason = "one argument per operand of the operation"
)]
pub(crate) fn attend_token(
    d: AttentionDims,
    gated_query: &[f32],
    key: &[f32],
    value: &[f32],
    norm_query: &[f32],
    norm_key: &[f32],
    position: usize,
    visible: Option<&[usize]>,
    keys: &mut [f32],
    values: &mut [f32],
    r: Rounding,
) -> Vec<f32> {
    let hd = d.head_dim;
    let mut query = Vec::with_capacity(d.heads * hd);
    let mut gate = Vec::with_capacity(d.heads * hd);
    for chunk in gated_query.chunks(2 * hd).take(d.heads) {
        query.extend_from_slice(&chunk[..hd]);
        gate.extend_from_slice(&chunk[hd..]);
    }
    let cycle = |w: &[f32], times: usize| -> Vec<f32> {
        w.iter().cycle().take(w.len() * times).copied().collect()
    };
    let mut query = rms_norm(
        &query,
        &cycle(norm_query, d.heads),
        hd,
        d.epsilon,
        r,
        Summation::Sequential,
    );
    let mut key = rms_norm(
        key,
        &cycle(norm_key, d.kv_heads),
        hd,
        d.epsilon,
        r,
        Summation::Sequential,
    );
    let (cos, sin) = cos_sin(d.rope_base, d.rotary_dim, position, r);
    for head in query.chunks_mut(hd).chain(key.chunks_mut(hd)) {
        apply_rope(head, &cos, &sin, r);
    }
    let row = d.kv_heads * hd;
    keys[position * row..(position + 1) * row].copy_from_slice(&key);
    values[position * row..(position + 1) * row].copy_from_slice(value);
    let all: Vec<usize>;
    let positions = match visible {
        Some(list) => list,
        None => {
            all = (0..=position).collect();
            &all
        }
    };
    let group = d.heads / d.kv_heads;
    let mut out = Vec::with_capacity(d.heads * hd);
    for h in 0..d.heads {
        out.extend(attend_head(
            keys,
            values,
            d.kv_heads,
            h / group,
            positions,
            &query[h * hd..(h + 1) * hd],
            r,
        ));
    }
    for (o, g) in out.iter_mut().zip(&gate) {
        *o = r.r(*o * r.r(sigmoid(*g)));
    }
    out
}

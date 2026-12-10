use atlas_core::Summation;

use super::attention::{apply_rope, cos_sin, dot};
use super::norm::rms_norm;
use super::{Rounding, sum};

#[derive(Clone, Copy)]
pub(crate) struct IndexerDims {
    pub heads: usize,
    pub head_dim: usize,
    pub ratio: usize,
    pub rotary_dim: usize,
    pub epsilon: f32,
    pub rope_base: f32,
}

pub(crate) fn indexer_append(
    d: IndexerDims,
    key: &[f32],
    norm: &[f32],
    position: usize,
    tail: &mut [f32],
    pooled: &mut [f32],
    r: Rounding,
) {
    let hd = d.head_dim;
    let slot = position % d.ratio;
    tail[slot * hd..(slot + 1) * hd].copy_from_slice(&key[..hd]);
    if slot + 1 != d.ratio {
        return;
    }
    let mean: Vec<f32> = (0..hd)
        .map(|j| {
            let column: Vec<f32> = (0..d.ratio).map(|s| tail[s * hd + j]).collect();
            r.r(sum(&column) / d.ratio as f32)
        })
        .collect();
    let mut pooled_key = rms_norm(&mean, norm, hd, d.epsilon, r, Summation::Sequential);
    let group = position / d.ratio;
    let (cos, sin) = cos_sin(d.rope_base, d.rotary_dim, group * d.ratio, r);
    apply_rope(&mut pooled_key, &cos, &sin, r);
    pooled[group * hd..(group + 1) * hd].copy_from_slice(&pooled_key);
}

pub(crate) fn indexer_scores(
    d: IndexerDims,
    query: &[f32],
    norm: &[f32],
    position: usize,
    pooled: &[f32],
    groups: usize,
    r: Rounding,
) -> Vec<f32> {
    let hd = d.head_dim;
    let norms: Vec<f32> = norm.iter().cycle().take(hd * d.heads).copied().collect();
    let mut q = rms_norm(
        &query[..d.heads * hd],
        &norms,
        hd,
        d.epsilon,
        r,
        Summation::Sequential,
    );
    let (cos, sin) = cos_sin(d.rope_base, d.rotary_dim, position, r);
    for head in q.chunks_mut(hd) {
        apply_rope(head, &cos, &sin, r);
    }
    let scale = (hd as f64).sqrt() as f32;
    pooled[..groups * hd]
        .chunks(hd)
        .map(|key| {
            let per_head: Vec<f32> = q
                .chunks(hd)
                .map(|qh| {
                    let v = dot(qh, key);
                    if v > 0.0 { v } else { 0.0 }
                })
                .collect();
            sum(&per_head) / scale
        })
        .collect()
}

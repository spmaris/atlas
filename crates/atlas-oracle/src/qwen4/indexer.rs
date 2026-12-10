//! QSA indexer of the `indexed_attention` layers, token by token.
use super::config::{IndexerConfig, Qwen4Config};
use super::math::{Mat, Precision, Summation, dot, sum};
use super::norms::rms_norm;
use super::rope::{apply_rope, cos_sin, inv_freqs};

#[derive(Debug, Clone)]
pub struct IndexerWeights {
    /// `[(heads + 1) * head_dim, hidden]`.
    pub qk_proj: Mat,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
}

/// Per-layer decode state: what a backend must keep per sequence.
#[derive(Debug, Clone, Default)]
pub struct IndexerState {
    pub pooled: Vec<f32>,
    pub tail: Vec<f32>,
    pub last: Option<Selection>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Selection {
    pub groups: Vec<usize>,
    pub scores: Vec<f32>,
}

impl IndexerState {
    pub fn complete_groups(&self, head_dim: usize) -> usize {
        self.pooled.len() / head_dim
    }
}

#[allow(clippy::too_many_arguments)]
pub fn indexer_step(
    cfg: &Qwen4Config,
    icfg: &IndexerConfig,
    w: &IndexerWeights,
    st: &mut IndexerState,
    x: &[f32],
    position: usize,
    mode: Precision,
    order: Summation,
) -> Option<Vec<usize>> {
    let (nh, hd, ratio) = (icfg.heads, icfg.head_dim, icfg.ratio);
    st.last = None;
    let qk = w.qk_proj.linear(x, mode, order);
    st.tail.extend_from_slice(&qk[nh * hd..]);
    let inv = inv_freqs(cfg.rope_theta, cfg.rotary_dim);
    if st.tail.len() == ratio * hd {
        let group = st.complete_groups(hd);
        let pooled = pool(cfg, &st.tail, ratio, &w.k_norm, &inv, group * ratio, mode);
        st.pooled.extend(pooled);
        st.tail.clear();
    }
    let complete = st.complete_groups(hd);
    let group_budget = icfg.group_budget();
    if complete <= group_budget {
        return None;
    }
    let mut q = rms_norm(&qk[..nh * hd], &repeat(&w.q_norm, nh), hd, cfg.eps, mode);
    let (cos, sin) = cos_sin(&inv, position, mode);
    for head in q.chunks_mut(hd) {
        apply_rope(head, &cos, &sin, mode);
    }
    let scores = group_scores(&q, &st.pooled, hd);
    let groups = select_groups(&scores, group_budget);
    let mut visible: Vec<usize> = groups
        .iter()
        .flat_map(|g| g * ratio..(g + 1) * ratio)
        .collect();
    visible.extend(complete * ratio..=position);
    st.last = Some(Selection { groups, scores });
    Some(visible)
}

fn pool(
    cfg: &Qwen4Config,
    tail: &[f32],
    ratio: usize,
    k_norm: &[f32],
    inv: &[f32],
    start: usize,
    mode: Precision,
) -> Vec<f32> {
    let hd = tail.len() / ratio;
    let mean: Vec<f32> = (0..hd)
        .map(|j| {
            let column: Vec<f32> = (0..ratio).map(|r| tail[r * hd + j]).collect();
            mode.r(sum(&column) / ratio as f32)
        })
        .collect();
    let mut key = rms_norm(&mean, k_norm, hd, cfg.eps, mode);
    let (cos, sin) = cos_sin(inv, start, mode);
    apply_rope(&mut key, &cos, &sin, mode);
    key
}

pub fn group_scores(q: &[f32], pooled: &[f32], head_dim: usize) -> Vec<f32> {
    let scale = (head_dim as f64).sqrt() as f32;
    pooled
        .chunks(head_dim)
        .map(|key| {
            let per_head: Vec<f32> = q.chunks(head_dim).map(|qh| relu(dot(qh, key))).collect();
            sum(&per_head) / scale
        })
        .collect()
}

/// The `count` highest-scoring group indices ascending; equal scores prefer the lower index.
pub fn select_groups(scores: &[f32], count: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..scores.len()).collect();
    // `partial_cmp`, not `total_cmp`: -0.0 and 0.0 must tie.
    idx.sort_by(|a, b| {
        let by_score = scores[*b].partial_cmp(&scores[*a]);
        by_score.unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(b))
    });
    idx.truncate(count);
    idx.sort_unstable();
    idx
}

fn relu(x: f32) -> f32 {
    if x > 0.0 { x } else { 0.0 }
}

fn repeat(w: &[f32], times: usize) -> Vec<f32> {
    w.iter().cycle().take(w.len() * times).copied().collect()
}

//! Sparse MoE block: softmax router over all experts, top-k of the
//! probabilities, renormalisation, routed experts accumulated in ascending
//! expert-id order, then the sigmoid-gated shared expert.
use super::config::Qwen4Config;
use super::math::{Mat, Precision, Summation, exp, sigmoid, silu, sum};
use super::packed::PackedMat;
use crate::error::OracleError;

#[derive(Debug, Clone)]
pub struct MoeWeights {
    /// `[experts, hidden]`.
    pub router: Mat,
    pub shared_gate: Mat,
    pub shared_up: Mat,
    pub shared_down: Mat,
    /// `[1, hidden]`.
    pub shared_expert_gate: Mat,
}

/// An expert matrix: bf16, or 4-bit packed (`PackedMat`) from a quantised
/// checkpoint.
#[derive(Debug, Clone)]
pub enum ExpertMat {
    Bf16(Mat),
    Packed(PackedMat),
}

impl ExpertMat {
    pub fn linear(&self, x: &[f32], mode: Precision, order: Summation) -> Vec<f32> {
        match self {
            Self::Bf16(m) => m.linear(x, mode, order),
            Self::Packed(m) => m.linear(x, mode),
        }
    }

    pub fn linear_rows(
        &self,
        row0: usize,
        rows: usize,
        x: &[f32],
        mode: Precision,
        order: Summation,
    ) -> Vec<f32> {
        match self {
            Self::Bf16(m) => m.linear_rows(row0, rows, x, mode, order),
            Self::Packed(m) => m.linear_rows(row0, rows, x, mode),
        }
    }
}

/// One routed expert: `gate_up` is `[2 * inter, hidden]` (gate rows first,
/// up rows second), `down` is `[hidden, inter]`.
#[derive(Debug, Clone)]
pub struct ExpertWeights {
    pub gate_up: ExpertMat,
    pub down: ExpertMat,
}

pub struct MoeOutput {
    pub out: Vec<f32>,
    pub router_logits: Vec<f32>,
    /// Selected experts in descending probability order (ties: lower id).
    pub router_ids: Vec<usize>,
    /// Weights aligned with `router_ids`.
    pub router_weights: Vec<f32>,
}

/// Byte offset and length of expert `e` inside a fused `[E, rows, cols]`
/// bf16 tensor.
pub fn expert_byte_range(e: usize, rows: usize, cols: usize) -> (u64, usize) {
    let len = rows * cols * 2;
    ((e * len) as u64, len)
}

/// Softmax (f64-rounded exp) over the (rounded) logits, top-k by probability with a
/// stable descending order, optional renormalisation by the left-to-right sum
/// of the selected probabilities, then `rb`.
pub fn route(logits: &[f32], k: usize, norm_topk: bool, mode: Precision) -> (Vec<usize>, Vec<f32>) {
    let max = logits.iter().fold(f32::NEG_INFINITY, |m, l| m.max(*l));
    let exps: Vec<f32> = logits.iter().map(|l| exp(l - max)).collect();
    let total = sum(&exps);
    let probs: Vec<f32> = exps.iter().map(|e| e / total).collect();
    let mut order: Vec<usize> = (0..probs.len()).collect();
    order.sort_by(|a, b| probs[*b].total_cmp(&probs[*a])); // stable
    order.truncate(k);
    let mut weights: Vec<f32> = order.iter().map(|i| probs[*i]).collect();
    if norm_topk {
        let denom = sum(&weights);
        for w in &mut weights {
            *w /= denom;
        }
    }
    mode.round_all(&mut weights);
    (order, weights)
}

/// `down(rb(rb(silu(gate)) * up))` for an expert or the shared expert.
fn glu(gate: &[f32], up: &[f32], mode: Precision) -> Vec<f32> {
    gate.iter()
        .zip(up)
        .map(|(g, u)| mode.r(mode.r(silu(*g)) * u))
        .collect()
}

pub fn moe_step(
    cfg: &Qwen4Config,
    w: &MoeWeights,
    x: &[f32],
    mode: Precision,
    load_expert: &mut dyn FnMut(usize) -> Result<ExpertWeights, OracleError>,
) -> Result<MoeOutput, OracleError> {
    moe_step_forced(cfg, w, x, mode, Summation::Sequential, None, load_expert)
}

/// `moe_step` with the routing optionally replaced by `(ids, weights)`
/// (aligned lists); the router logits are still computed and reported.
pub fn moe_step_forced(
    cfg: &Qwen4Config,
    w: &MoeWeights,
    x: &[f32],
    mode: Precision,
    order: Summation,
    forced: Option<(&[usize], &[f32])>,
    load_expert: &mut dyn FnMut(usize) -> Result<ExpertWeights, OracleError>,
) -> Result<MoeOutput, OracleError> {
    let shared_gate = w.shared_gate.linear(x, mode, order);
    let shared_up = w.shared_up.linear(x, mode, order);
    let shared = w
        .shared_down
        .linear(&glu(&shared_gate, &shared_up, mode), mode, order);
    let router_logits = w.router.linear(x, mode, order);
    let (ids, weights) = match forced {
        Some((ids, weights)) => (ids.to_vec(), weights.to_vec()),
        None => route(&router_logits, cfg.experts_per_token, cfg.norm_topk, mode),
    };
    let mut by_id: Vec<usize> = (0..ids.len()).collect();
    by_id.sort_by_key(|p| ids[*p]);
    let mut acc = vec![0.0_f32; cfg.hidden];
    for p in by_id {
        let expert = load_expert(ids[p])?;
        let inter = cfg.moe_inter;
        let gate = expert.gate_up.linear_rows(0, inter, x, mode, order);
        let up = expert.gate_up.linear_rows(inter, inter, x, mode, order);
        let down = expert.down.linear(&glu(&gate, &up, mode), mode, order);
        for (a, d) in acc.iter_mut().zip(&down) {
            *a = mode.r(*a + mode.r(*d * weights[p]));
        }
    }
    let gate = mode.r(sigmoid(w.shared_expert_gate.linear(x, mode, order)[0]));
    let out = acc
        .iter()
        .zip(&shared)
        .map(|(a, s)| mode.r(a + mode.r(gate * s)))
        .collect();
    Ok(MoeOutput {
        out,
        router_logits,
        router_ids: ids,
        router_weights: weights,
    })
}

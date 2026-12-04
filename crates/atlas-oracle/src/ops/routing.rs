use crate::config::ScoreFunc;
use crate::error::OracleError;

use super::{sigmoid, sqrt_softplus};

#[derive(Debug, Clone, Copy)]
pub struct GateParams {
    pub topk: usize,
    pub score_func: ScoreFunc,
    pub route_scale: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Routed {
    pub ids: Vec<usize>,
    pub scores: Vec<f32>,
    pub weights: Vec<f32>,
}

/// `Gate.forward` (model.py:564-584) for one token. `logits` is the f32
/// router GEMM output. `bias` (score layers only) shifts selection but never
/// the weights. `forced` supplies the selected ids directly: the `tid2eid`
/// row on hash layers, or a pinned (teacher-forced) set; the weights still
/// come from the oracle's own unbiased scores at those ids. Ties in selection
/// resolve to the lower expert id.
pub fn route(
    logits: &[f32],
    bias: Option<&[f32]>,
    forced: Option<&[usize]>,
    params: &GateParams,
) -> Result<Routed, OracleError> {
    let experts = logits.len();
    let invalid = |reason: &'static str| Err(OracleError::InvalidRouting { reason });
    if params.topk == 0 || params.topk > experts {
        return invalid("topk must be in 1..=expert count");
    }
    let scores: Vec<f32> = match params.score_func {
        ScoreFunc::Softmax => {
            let max = logits.iter().fold(f32::NEG_INFINITY, |acc, v| acc.max(*v));
            let exps: Vec<f32> = logits.iter().map(|v| (v - max).exp()).collect();
            let mut total = 0.0_f32;
            for e in &exps {
                total += e;
            }
            exps.iter().map(|e| e / total).collect()
        }
        ScoreFunc::Sigmoid => logits.iter().map(|v| sigmoid(*v)).collect(),
        ScoreFunc::SqrtSoftplus => logits.iter().map(|v| sqrt_softplus(*v)).collect(),
    };
    let ids: Vec<usize> = match forced {
        Some(ids) => {
            if ids.len() != params.topk {
                return invalid("forced id count differs from topk");
            }
            if ids.iter().any(|id| *id >= experts) {
                return invalid("forced expert id is out of range");
            }
            let mut sorted = ids.to_vec();
            sorted.sort_unstable();
            sorted.dedup();
            if sorted.len() != ids.len() {
                return invalid("forced expert ids contain a duplicate");
            }
            ids.to_vec()
        }
        None => {
            let selection: Vec<f32> = match bias {
                Some(bias) if bias.len() == experts => {
                    scores.iter().zip(bias.iter()).map(|(s, b)| s + b).collect()
                }
                Some(_) => return invalid("bias length differs from the expert count"),
                None => scores.clone(),
            };
            let mut order: Vec<usize> = (0..experts).collect();
            order.sort_by(|a, b| {
                selection[*b]
                    .total_cmp(&selection[*a])
                    .then_with(|| a.cmp(b))
            });
            order.truncate(params.topk);
            order
        }
    };
    let mut weights: Vec<f32> = ids.iter().map(|id| scores[*id]).collect();
    if params.score_func != ScoreFunc::Softmax {
        let mut total = 0.0_f32;
        for w in &weights {
            total += w;
        }
        for w in weights.iter_mut() {
            *w /= total;
        }
    }
    for w in weights.iter_mut() {
        *w *= params.route_scale;
    }
    Ok(Routed {
        ids,
        scores,
        weights,
    })
}

use crate::config::NumericsMode;
use crate::error::OracleError;

use super::{bf, dot_blocked, matvec_dense, rsqrt, sigmoid};

#[derive(Debug, Clone, PartialEq)]
pub struct HcCoeffs {
    pub pre: Vec<f32>,
    pub post: Vec<f32>,
    pub comb: Vec<f32>,
}

/// `hc_split_sinkhorn_kernel` (kernel.py:371-427), followed literally:
/// pre = sigmoid(m*s0 + b) + eps; post = 2*sigmoid(m*s1 + b); comb = row
/// softmax + eps, then a column normalise `c / (colsum + eps)`, then
/// `iters - 1` repetitions of row normalise and column normalise.
pub fn hc_split_sinkhorn(
    mixes: &[f32],
    scale: &[f32],
    base: &[f32],
    hc: usize,
    iters: usize,
    eps: f32,
) -> HcCoeffs {
    let pre: Vec<f32> = (0..hc)
        .map(|j| sigmoid(mixes[j] * scale[0] + base[j]) + eps)
        .collect();
    let post: Vec<f32> = (0..hc)
        .map(|j| 2.0 * sigmoid(mixes[j + hc] * scale[1] + base[j + hc]))
        .collect();
    let mut comb = vec![0.0_f32; hc * hc];
    for j in 0..hc {
        for k in 0..hc {
            let index = j * hc + k + 2 * hc;
            comb[j * hc + k] = mixes[index] * scale[2] + base[index];
        }
    }
    // comb = comb.softmax(-1) + eps
    for j in 0..hc {
        let row = &mut comb[j * hc..(j + 1) * hc];
        let row_max = row.iter().fold(f32::NEG_INFINITY, |acc, v| acc.max(*v));
        for value in row.iter_mut() {
            *value = (*value - row_max).exp();
        }
        let row_sum: f32 = row.iter().sum();
        for value in row.iter_mut() {
            *value = *value / row_sum + eps;
        }
    }
    // comb = comb / (comb.sum(-2) + eps)
    normalise_columns(&mut comb, hc, eps);
    for _ in 0..iters.saturating_sub(1) {
        // comb = comb / (comb.sum(-1) + eps)
        for j in 0..hc {
            let row = &mut comb[j * hc..(j + 1) * hc];
            let row_sum: f32 = row.iter().sum();
            for value in row.iter_mut() {
                *value /= row_sum + eps;
            }
        }
        normalise_columns(&mut comb, hc, eps);
    }
    HcCoeffs { pre, post, comb }
}

fn normalise_columns(comb: &mut [f32], hc: usize, eps: f32) {
    for k in 0..hc {
        let mut col_sum = 0.0_f32;
        for j in 0..hc {
            col_sum += comb[j * hc + k];
        }
        for j in 0..hc {
            comb[j * hc + k] /= col_sum + eps;
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct HcParams {
    pub hc: usize,
    pub dim: usize,
    pub sinkhorn_iters: usize,
    pub norm_eps: f32,
    pub eps: f32,
}

/// `Block.hc_pre` (model.py:673-681): flatten the streams, `mixes = hc_fn . x *
/// rsqrt(mean(x^2) + eps)`, split + Sinkhorn, then `y = sum_h pre[h] * x[h]`
/// rounded to BF16 under UpstreamQat. Returns `y[dim]` and the coefficients.
pub fn hc_pre(
    streams: &[f32],
    hc_fn: &[f32],
    hc_scale: &[f32],
    hc_base: &[f32],
    params: &HcParams,
    mode: NumericsMode,
) -> Result<(Vec<f32>, HcCoeffs), OracleError> {
    let mix_hc = (2 + params.hc) * params.hc;
    if streams.len() != params.hc * params.dim || hc_fn.len() != mix_hc * streams.len() {
        return Err(OracleError::InvalidShape {
            what: "hc_pre operands",
        });
    }
    let variance = dot_blocked(streams, streams) / streams.len() as f32;
    let factor = rsqrt(variance + params.norm_eps);
    let mixes: Vec<f32> = matvec_dense(streams, hc_fn, mix_hc, streams.len())?
        .into_iter()
        .map(|m| m * factor)
        .collect();
    let coeffs = hc_split_sinkhorn(
        &mixes,
        hc_scale,
        hc_base,
        params.hc,
        params.sinkhorn_iters,
        params.eps,
    );
    let mut y = vec![0.0_f32; params.dim];
    for (d, slot) in y.iter_mut().enumerate() {
        let mut sum = 0.0_f32;
        for h in 0..params.hc {
            sum += coeffs.pre[h] * streams[h * params.dim + d];
        }
        *slot = bf(mode, sum);
    }
    Ok((y, coeffs))
}

/// `Block.hc_post` (model.py:683-686): `y[k][d] = post[k] * x[d] +
/// sum_j comb[j][k] * residual[j][d]`, rounded to BF16 under UpstreamQat
/// (`y.type_as(x)`, with `x` the BF16 sublayer output).
pub fn hc_post(
    x: &[f32],
    residual: &[f32],
    post: &[f32],
    comb: &[f32],
    hc: usize,
    mode: NumericsMode,
) -> Vec<f32> {
    let dim = x.len();
    let mut y = vec![0.0_f32; hc * dim];
    for k in 0..hc {
        for d in 0..dim {
            let mut sum = 0.0_f32;
            for j in 0..hc {
                sum += comb[j * hc + k] * residual[j * dim + d];
            }
            y[k * dim + d] = bf(mode, post[k] * x[d] + sum);
        }
    }
    y
}

pub fn hc_head(
    streams: &[f32],
    hc_fn: &[f32],
    hc_scale: &[f32],
    hc_base: &[f32],
    params: &HcParams,
    mode: NumericsMode,
) -> Result<Vec<f32>, OracleError> {
    if streams.len() != params.hc * params.dim || hc_fn.len() != params.hc * streams.len() {
        return Err(OracleError::InvalidShape {
            what: "hc_head operands",
        });
    }
    let variance = dot_blocked(streams, streams) / streams.len() as f32;
    let factor = rsqrt(variance + params.norm_eps);
    let mixes = matvec_dense(streams, hc_fn, params.hc, streams.len())?;
    let pre: Vec<f32> = mixes
        .iter()
        .enumerate()
        .map(|(h, m)| sigmoid(m * factor * hc_scale[0] + hc_base[h]) + params.eps)
        .collect();
    let mut y = vec![0.0_f32; params.dim];
    for (d, slot) in y.iter_mut().enumerate() {
        let mut sum = 0.0_f32;
        for h in 0..params.hc {
            sum += pre[h] * streams[h * params.dim + d];
        }
        *slot = bf(mode, sum);
    }
    Ok(y)
}

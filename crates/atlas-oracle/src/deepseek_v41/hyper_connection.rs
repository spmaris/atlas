//! Hyper-connections (`Block.hc_*`, model.py:950-996, and
//! `hc_split_sinkhorn_kernel`, kernel.py). The residual state is `streams`
//! copies of the hidden vector, stored one after another.
use crate::config::NumericsMode;

use super::math::{inverse_rms, sigmoid, stored};
use super::matrix::DenseMatrix;

#[derive(Debug, Clone)]
pub struct HyperConnection {
    /// `hc_*_fn`: `[mix_width, streams * dim]`.
    pub projection: DenseMatrix,
    pub base: Vec<f32>,
    pub scale: Vec<f32>,
    pub streams: usize,
    pub sinkhorn_iters: usize,
    pub norm_eps: f32,
    pub eps: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Mixes {
    /// Collapses the streams for the NEXT sublayer, not for this one.
    pub pre: Vec<f32>,
    pub post: Vec<f32>,
    /// `[from, to]`, close to doubly stochastic.
    pub comb: Vec<f32>,
}

/// The mix in front of the first sublayer: stream 0 alone.
pub fn initial_pre_mix(streams: usize) -> Vec<f32> {
    let mut pre = vec![0.0; streams];
    if let Some(first) = pre.first_mut() {
        *first = 1.0;
    }
    pre
}

/// `hc_pre`: the weighted sum of the streams.
pub fn collapse(state: &[f32], pre: &[f32], mode: NumericsMode) -> Vec<f32> {
    let dim = state.len() / pre.len();
    (0..dim)
        .map(|feature| {
            let mut total = 0.0_f32;
            for (stream, weight) in state.chunks(dim).zip(pre) {
                total += weight * stream[feature];
            }
            stored(mode, total)
        })
        .collect()
}

/// `hc_post`: the sublayer output goes to every stream, on top of the streams
/// mixed through `comb`.
pub fn expand(output: &[f32], state: &[f32], mixes: &Mixes, mode: NumericsMode) -> Vec<f32> {
    let dim = output.len();
    let streams = mixes.post.len();
    let mut next = Vec::with_capacity(state.len());
    for to in 0..streams {
        for feature in 0..dim {
            let mut mixed = 0.0_f32;
            for from in 0..streams {
                mixed += mixes.comb[from * streams + to] * state[from * dim + feature];
            }
            next.push(stored(mode, mixes.post[to] * output[feature] + mixed));
        }
    }
    next
}

impl HyperConnection {
    /// `hc_mixes`: the coefficients of one sublayer from the whole state.
    pub fn mixes(&self, state: &[f32]) -> Mixes {
        let norm = inverse_rms(state, self.norm_eps);
        let raw: Vec<f32> = self
            .projection
            .product(state)
            .into_iter()
            .map(|mix| mix * norm)
            .collect();
        self.split(&raw)
    }

    fn split(&self, raw: &[f32]) -> Mixes {
        let n = self.streams;
        let value = |index: usize, part: usize| raw[index] * self.scale[part] + self.base[index];
        let pre = (0..n).map(|j| sigmoid(value(j, 0)) + self.eps).collect();
        let post = (n..2 * n).map(|j| 2.0 * sigmoid(value(j, 1))).collect();
        let mut comb: Vec<f32> = (2 * n..(2 + n) * n).map(|j| value(j, 2)).collect();
        for row in comb.chunks_mut(n) {
            let top = row.iter().fold(f32::NEG_INFINITY, |top, x| top.max(*x));
            let mut total = 0.0_f32;
            for x in row.iter_mut() {
                *x = (*x - top).exp();
                total += *x;
            }
            for x in row.iter_mut() {
                *x = *x / total + self.eps;
            }
        }
        self.normalise_columns(&mut comb);
        for _ in 1..self.sinkhorn_iters {
            for row in comb.chunks_mut(n) {
                let mut total = 0.0_f32;
                for x in row.iter() {
                    total += *x;
                }
                for x in row.iter_mut() {
                    *x /= total + self.eps;
                }
            }
            self.normalise_columns(&mut comb);
        }
        Mixes { pre, post, comb }
    }

    fn normalise_columns(&self, comb: &mut [f32]) {
        let n = self.streams;
        for column in 0..n {
            let mut total = 0.0_f32;
            for row in 0..n {
                total += comb[row * n + column];
            }
            for row in 0..n {
                comb[row * n + column] /= total + self.eps;
            }
        }
    }
}

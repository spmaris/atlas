//! Routing and experts (`Gate`, `Expert`, `MoE`, model.py:794-906).
use crate::config::NumericsMode;

use super::math::{silu, softplus, stored, top_indices};
use super::matrix::{DenseMatrix, QuantMatrix};

#[derive(Debug, Clone)]
pub struct Router {
    pub weight: DenseMatrix,
    /// Steers the choice of experts, not their weights. The image bias
    /// (`bias_vl`) is not used for text.
    pub bias: Vec<f32>,
    pub active: usize,
    pub route_scale: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Route {
    pub ids: Vec<usize>,
    pub weights: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct Expert {
    pub w1: QuantMatrix,
    pub w2: QuantMatrix,
    pub w3: QuantMatrix,
    pub limit: f32,
}

impl Router {
    pub fn route(&self, x: &[f32]) -> Route {
        let scores: Vec<f32> = self
            .weight
            .product(x)
            .into_iter()
            .map(|logit| softplus(logit).sqrt())
            .collect();
        let biased: Vec<f32> = scores.iter().zip(&self.bias).map(|(s, b)| s + b).collect();
        let ids = top_indices(&biased, self.active);
        let mut total = 0.0_f32;
        for id in &ids {
            total += scores[*id];
        }
        let weights = ids
            .iter()
            .map(|id| scores[*id] / (total + 1e-20) * self.route_scale)
            .collect();
        Route { ids, weights }
    }
}

impl Expert {
    /// The output and how many values the limit cut. `weight` is `None` for
    /// the shared expert.
    pub fn forward(&self, x: &[f32], weight: Option<f32>, mode: NumericsMode) -> (Vec<f32>, usize) {
        let gate = self.w1.product(x, mode);
        let up = self.w3.product(x, mode);
        let clamped = gate.iter().filter(|gate| **gate > self.limit).count()
            + up.iter().filter(|up| up.abs() > self.limit).count();
        let inner: Vec<f32> = gate
            .iter()
            .zip(&up)
            .map(|(gate, up)| {
                let value = silu(gate.min(self.limit)) * up.clamp(-self.limit, self.limit);
                let value = match weight {
                    Some(weight) => weight * value,
                    None => value,
                };
                stored(mode, value)
            })
            .collect();
        (self.w2.product(&inner, mode), clamped)
    }
}

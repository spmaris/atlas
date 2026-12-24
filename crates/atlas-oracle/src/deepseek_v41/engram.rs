//! `Engram.forward` (model.py:296-365): an n-gram table lookup added to every
//! stream behind a gate.
use crate::config::NumericsMode;

use super::math::{inverse_rms, sigmoid, stored};
use super::matrix::QuantMatrix;

/// `clamp_value`: smallest magnitude under the square root of the gate.
const GATE_FLOOR: f32 = 1e-6;

#[derive(Debug, Clone)]
pub struct Engram {
    /// Rows of the looked-up values to one key per stream, then one value.
    pub wkv: QuantMatrix,
    pub q_weight: Vec<f32>,
    pub k_weight: Vec<f32>,
    pub dim: usize,
    pub norm_eps: f32,
}

impl Engram {
    /// The gate per stream and the new streams. `looked_up` is the
    /// concatenation of the table rows of this token.
    pub fn apply(
        &self,
        state: &[f32],
        looked_up: &[f32],
        mode: NumericsMode,
    ) -> (Vec<f32>, Vec<f32>) {
        let projected = self.wkv.product(looked_up, mode);
        let (keys, value) = projected.split_at(state.len());
        let root = (self.dim as f64).powf(-0.5) as f32;
        let mut gates = Vec::new();
        let mut next = Vec::with_capacity(state.len());
        for (stream, (h, key)) in state
            .chunks(self.dim)
            .zip(keys.chunks(self.dim))
            .enumerate()
        {
            let mut total = 0.0_f32;
            for feature in 0..self.dim {
                let index = stream * self.dim + feature;
                let weight = self.q_weight[index] * self.k_weight[index];
                total += h[feature] * weight * key[feature];
            }
            let norm = inverse_rms(h, self.norm_eps) * inverse_rms(key, self.norm_eps);
            let match_score = total * norm * root;
            let gate = sigmoid(
                match_score
                    .abs()
                    .max(GATE_FLOOR)
                    .sqrt()
                    .copysign(match_score),
            );
            next.extend(
                h.iter()
                    .zip(value)
                    .map(|(h, value)| stored(mode, h + gate * value)),
            );
            gates.push(gate);
        }
        (gates, next)
    }
}

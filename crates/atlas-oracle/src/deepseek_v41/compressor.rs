//! `Compressor` (model.py:429-485): pools `ratio` tokens into one latent. The
//! latent is returned before any rotation, because the index key is made from
//! that form.
use crate::config::NumericsMode;

use super::math::{rms_norm, stored};
use super::matrix::DenseMatrix;

#[derive(Debug, Clone)]
pub struct Compressor {
    pub ratio: usize,
    pub wkv: DenseMatrix,
    /// Present for ratios above 1 only.
    pub wgate: Option<DenseMatrix>,
    pub norm: Vec<f32>,
    pub norm_eps: f32,
}

/// Key values and gate scores of one token, kept in F32.
#[derive(Debug, Clone)]
struct Member {
    kv: Vec<f32>,
    gate: Vec<f32>,
}

/// The tokens of a group that is still filling up.
#[derive(Debug, Clone, Default)]
pub struct GroupTail {
    members: Vec<Member>,
}

impl GroupTail {
    pub fn len(&self) -> usize {
        self.members.len()
    }

    pub fn is_empty(&self) -> bool {
        self.members.is_empty()
    }
}

impl Compressor {
    /// First chunk: one latent per complete group; the rest waits in `tail`.
    pub fn compress_chunk(
        &self,
        xs: &[Vec<f32>],
        tail: &mut GroupTail,
        mode: NumericsMode,
    ) -> Vec<Vec<f32>> {
        let gate = match &self.wgate {
            Some(gate) => gate,
            None => return xs.iter().map(|x| self.project(x, mode)).collect(),
        };
        let members: Vec<Member> = xs.iter().map(|x| self.member(x, gate)).collect();
        let complete = members.len() - members.len() % self.ratio;
        tail.members = members[complete..].to_vec();
        members[..complete]
            .chunks(self.ratio)
            .map(|group| self.pool(group, mode))
            .collect()
    }

    /// One more token: a latent when it completes a group.
    pub fn compress_step(
        &self,
        x: &[f32],
        tail: &mut GroupTail,
        mode: NumericsMode,
    ) -> Option<Vec<f32>> {
        let gate = match &self.wgate {
            Some(gate) => gate,
            None => return Some(self.project(x, mode)),
        };
        tail.members.push(self.member(x, gate));
        if tail.members.len() < self.ratio {
            return None;
        }
        let group = std::mem::take(&mut tail.members);
        Some(self.pool(&group, mode))
    }

    /// Ratio 1: a plain BF16 projection.
    fn project(&self, x: &[f32], mode: NumericsMode) -> Vec<f32> {
        let kv: Vec<f32> = self
            .wkv
            .product(x)
            .into_iter()
            .map(|value| stored(mode, value))
            .collect();
        rms_norm(&kv, &self.norm, self.norm_eps, mode)
    }

    fn member(&self, x: &[f32], gate: &DenseMatrix) -> Member {
        Member {
            kv: self.wkv.product(x),
            gate: gate.product(x),
        }
    }

    /// Per feature: softmax of the gate over the group, then the weighted sum.
    fn pool(&self, group: &[Member], mode: NumericsMode) -> Vec<f32> {
        let pooled: Vec<f32> = (0..self.norm.len())
            .map(|feature| {
                let top = group.iter().fold(f32::NEG_INFINITY, |top, member| {
                    top.max(member.gate[feature])
                });
                let mut share_sum = 0.0_f32;
                for member in group {
                    share_sum += (member.gate[feature] - top).exp();
                }
                let mut total = 0.0_f32;
                for member in group {
                    let share = (member.gate[feature] - top).exp() / share_sum;
                    total += member.kv[feature] * share;
                }
                stored(mode, total)
            })
            .collect();
        rms_norm(&pooled, &self.norm, self.norm_eps, mode)
    }
}

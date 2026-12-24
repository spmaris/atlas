//! `Indexer` and `select_candidate_blocks` (model.py:488-611): scores the
//! compressed rows for one query and keeps the best.
use crate::config::NumericsMode;

use super::config::{CandidateConfig, QUANT_BLOCK};
use super::math::{Rotary, dot, rms_norm, stored, top_indices};
use super::matrix::{DenseMatrix, QuantMatrix};
use super::quantisers::{Fp4Scale, fake_quantise_fp4};
use super::roles::CandidateRole;

/// Turns latents into index keys; only layers with their own compressor have
/// one.
#[derive(Debug, Clone)]
pub struct KeyProjection {
    pub wk: DenseMatrix,
    pub norm: Vec<f32>,
    pub norm_eps: f32,
}

#[derive(Debug, Clone)]
pub struct Indexer {
    pub wq_b: QuantMatrix,
    pub weights_proj: DenseMatrix,
    pub key: Option<KeyProjection>,
    pub n_heads: usize,
    pub head_dim: usize,
    pub topk: usize,
    pub role: CandidateRole,
    pub candidates: Option<CandidateConfig>,
}

/// What one query keeps.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Selection {
    /// Chosen compressed rows, ascending.
    pub rows: Vec<usize>,
    /// Scores of the rows visible to the query, before the candidate mask.
    pub scores: Vec<f32>,
    /// The published candidate mask over the visible rows.
    pub candidates: Option<Vec<bool>>,
}

impl KeyProjection {
    /// Index key of a latent whose group starts at `position`.
    pub fn key(
        &self,
        latent: &[f32],
        rotary: &Rotary,
        position: usize,
        mode: NumericsMode,
    ) -> Vec<f32> {
        let projected: Vec<f32> = self
            .wk
            .product(latent)
            .into_iter()
            .map(|value| stored(mode, value))
            .collect();
        let mut key = rms_norm(&projected, &self.norm, self.norm_eps, mode);
        rotary.rotate(&mut key, position, false, mode);
        fake_quantise_fp4(&mut key, QUANT_BLOCK, Fp4Scale::PowerOfTwo, mode);
        key
    }
}

impl Indexer {
    /// Scores of one query against `keys`. Every step below is a BF16 tensor
    /// in the reference: head products, scaled head weights, weighted heads
    /// and their sum.
    pub fn scores(
        &self,
        x: &[f32],
        query_latent: &[f32],
        keys: &[Vec<f32>],
        rotary: &Rotary,
        position: usize,
        mode: NumericsMode,
    ) -> Vec<f32> {
        let mut query = self.wq_b.product(query_latent, mode);
        for head in query.chunks_mut(self.head_dim) {
            rotary.rotate(head, position, false, mode);
        }
        fake_quantise_fp4(&mut query, QUANT_BLOCK, Fp4Scale::PowerOfTwo, mode);
        let scale = ((self.head_dim as f64).powf(-0.5) * (self.n_heads as f64).powf(-0.5)) as f32;
        let weights: Vec<f32> = self
            .weights_proj
            .product(x)
            .into_iter()
            .map(|weight| stored(mode, stored(mode, weight) * scale))
            .collect();
        keys.iter()
            .map(|key| {
                let mut total = 0.0_f32;
                for (head, weight) in query.chunks(self.head_dim).zip(&weights) {
                    let score = stored(mode, dot(head, key)).max(0.0);
                    total += stored(mode, score * weight);
                }
                stored(mode, total)
            })
            .collect()
    }

    /// Applies the layer's candidate role to the scores of all rows made so
    /// far, of which the query may see the first `visible`.
    pub fn select(
        &self,
        scores: Vec<f32>,
        visible: usize,
        published: Option<&[bool]>,
    ) -> Selection {
        let mut masked = scores.clone();
        for score in masked.iter_mut().skip(visible) {
            *score = f32::NEG_INFINITY;
        }
        let mut own_candidates = None;
        match (self.role, &self.candidates, published) {
            (CandidateRole::Produce, Some(config), _) => {
                let mut mask =
                    candidate_mask(&masked, visible, config.topk_blocks, config.block_size);
                mask.truncate(visible);
                own_candidates = Some(mask);
            }
            (CandidateRole::Restrict, _, Some(mask)) => {
                for (score, keep) in masked.iter_mut().zip(mask) {
                    if !keep {
                        *score = f32::NEG_INFINITY;
                    }
                }
            }
            _ => {}
        }
        let mut scores = scores;
        scores.truncate(visible);
        Selection {
            rows: select_rows(&masked, visible, self.topk),
            scores,
            candidates: own_candidates,
        }
    }
}

/// The `topk` best rows in ascending order, without those past `visible`
/// (model.py:578-581). The reference drops unreachable picks only: a visible
/// row outside the candidates is kept when fewer candidates than `topk` exist.
pub fn select_rows(scores: &[f32], visible: usize, topk: usize) -> Vec<usize> {
    let mut rows = top_indices(scores, topk);
    rows.retain(|row| *row < visible);
    rows.sort_unstable();
    rows
}

/// `select_candidate_blocks` (model.py:584-611) for one query. `scores` holds
/// minus infinity where the query cannot reach.
pub fn candidate_mask(
    scores: &[f32],
    visible: usize,
    topk_blocks: usize,
    block_size: usize,
) -> Vec<bool> {
    let mut blocks: Vec<f32> = scores
        .chunks(block_size)
        .map(|block| block.iter().fold(f32::NEG_INFINITY, |top, x| top.max(*x)))
        .collect();
    // The block with the newest visible row always stays.
    if visible > 0 {
        blocks[(visible - 1) / block_size] = f32::INFINITY;
    }
    let mut keep = vec![false; blocks.len()];
    for block in top_indices(&blocks, topk_blocks) {
        keep[block] = blocks[block] > f32::NEG_INFINITY;
    }
    (0..scores.len())
        .map(|row| keep[row / block_size])
        .collect()
}

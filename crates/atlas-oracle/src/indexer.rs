//! `Indexer` (model.py:393-434) for ratio-4 layers, evaluated for one query
//! position over the full-sequence compressed rows (the `start_pos == 0`
//! prefill branch, with its causal mask applied as "only rows whose window
//! ended at or before the query position are scored").
//!
//! Emulation limits: BF16 torch ops (einsum, relu, multiply, head sum) are
//! modelled as an f32 computation rounded to BF16 after each op under
//! UpstreamQat; the einsum and head-sum f32 accumulation orders are not those
//! of cuBLAS / the torch reduction. `torch.topk` tie order is unspecified; the
//! oracle selects the lower compressed-row index, and returns the selection
//! in score-descending order.
use super::compressor::CompressorWeights;
use super::config::{ModelArgs, NumericsMode};
use super::error::OracleError;
use super::model::{load_fp8, read_floats};
use super::ops::{self, Weight};
use super::rotate_quant;
use super::safetensors::Checkpoint;

pub struct IndexerWeights {
    wq_b: Weight,
    weights_proj: Vec<f32>,
    pub compressor: CompressorWeights,
}

#[derive(Clone, Copy)]
pub struct IndexerQuery<'a> {
    pub x: &'a [f32],
    pub qr: &'a [f32],
    pub position: usize,
}

impl IndexerWeights {
    pub fn load(
        checkpoint: &Checkpoint,
        args: &ModelArgs,
        layer: usize,
    ) -> Result<Self, OracleError> {
        let prefix = format!("layers.{layer}.attn.indexer");
        Ok(Self {
            wq_b: load_fp8(
                checkpoint,
                &format!("{prefix}.wq_b"),
                args.index_n_heads * args.index_head_dim,
                args.q_lora_rank,
            )?,
            weights_proj: read_floats(
                checkpoint,
                &format!("{prefix}.weights_proj.weight"),
                &[args.index_n_heads, args.dim],
            )?,
            compressor: CompressorWeights::load(
                checkpoint,
                args,
                &format!("{prefix}.compressor"),
                4,
                args.index_head_dim,
            )?,
        })
    }

    pub fn select(
        &self,
        args: &ModelArgs,
        query: &IndexerQuery<'_>,
        rows: &[Vec<f32>],
        inv_freqs: &[f32],
        mode: NumericsMode,
    ) -> Result<Vec<usize>, OracleError> {
        let scores = self.scores(args, query, rows, inv_freqs, mode)?;
        Ok(Self::top_k(args, &scores))
    }

    pub fn scores(
        &self,
        args: &ModelArgs,
        query: &IndexerQuery<'_>,
        rows: &[Vec<f32>],
        inv_freqs: &[f32],
        mode: NumericsMode,
    ) -> Result<Vec<f32>, OracleError> {
        let IndexerQuery { x, qr, position } = *query;
        let (heads, head_dim, rope_dim) =
            (args.index_n_heads, args.index_head_dim, args.rope_head_dim);
        if head_dim <= rope_dim {
            return Err(OracleError::InvalidConfig {
                field: "index_head_dim",
                reason: "must be wider than rope_head_dim",
            });
        }
        let visible = (position + 1) / self.compressor.ratio;
        if rows.len() < visible {
            return Err(OracleError::InvalidShape {
                what: "indexer rows do not cover the visible windows",
            });
        }
        // q: wq_b, RoPE on the last rope dims, Hadamard, FP4 fake-quant
        // (model.py:417-421).
        let mut q = ops::linear(qr, &self.wq_b, mode)?;
        for head in q.chunks_mut(head_dim) {
            ops::apply_rope(
                &mut head[head_dim - rope_dim..],
                inv_freqs,
                position,
                false,
                mode,
            );
            rotate_quant::hadamard_rotate(head, mode)?;
            if mode == NumericsMode::UpstreamQat {
                rotate_quant::fake_quant_fp4(head)?;
            }
        }
        // weights_proj is a BF16 Linear (output BF16), then the python-float
        // multiply (model.py:423).
        let scale = ((head_dim as f64).powf(-0.5) * (heads as f64).powf(-0.5)) as f32;
        let mut weights = ops::matvec_dense(x, &self.weights_proj, heads, args.dim)?;
        for weight in weights.iter_mut() {
            *weight = ops::bf(mode, ops::bf(mode, *weight) * scale);
        }
        let mut scores = Vec::with_capacity(visible);
        for row in &rows[..visible] {
            let mut total = 0.0_f32;
            for (head, q_head) in q.chunks(head_dim).enumerate() {
                let dot = ops::bf(mode, ops::dot_blocked(q_head, row));
                total += ops::bf(mode, dot.max(0.0) * weights[head]);
            }
            scores.push(ops::bf(mode, total));
        }
        Ok(scores)
    }

    /// The `min(index_topk, scores.len())` highest-scoring rows of `scores`
    /// (one per visible row), score-descending, ties to the lower row index.
    pub fn top_k(args: &ModelArgs, scores: &[f32]) -> Vec<usize> {
        let mut scores: Vec<(usize, f32)> = scores.iter().copied().enumerate().collect();
        // partial_cmp: +0.0 and -0.0 are one tie, as in torch.
        scores.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        scores.truncate(args.index_topk);
        scores.into_iter().map(|(row, _)| row).collect()
    }
}

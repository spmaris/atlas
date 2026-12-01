//! `Compressor` (model.py:279-390) in its full-sequence form: the
//! `start_pos == 0` prefill branch (model.py:318-340, 357-370) over a whole
//! token sequence, with no incremental state. Compressed row `j` pools tokens
//! `j * ratio .. (j + 1) * ratio` (plus, for ratio 4, the previous window's
//! first-half channels); a trailing partial window yields no row.
use super::config::{ModelArgs, NumericsMode};
use super::error::OracleError;
use super::formats;
use super::model::read_floats;
use super::ops;
use super::rotate_quant;
use super::safetensors::Checkpoint;

pub struct CompressorWeights {
    pub ratio: usize,
    pub head_dim: usize,
    ape: Vec<f32>,
    wkv: Vec<f32>,
    wgate: Vec<f32>,
    norm: Vec<f32>,
}

impl CompressorWeights {
    pub fn load(
        checkpoint: &Checkpoint,
        args: &ModelArgs,
        prefix: &str,
        ratio: usize,
        head_dim: usize,
    ) -> Result<Self, OracleError> {
        let width = if ratio == 4 { 2 } else { 1 } * head_dim;
        Ok(Self {
            ratio,
            head_dim,
            ape: read_floats(checkpoint, &format!("{prefix}.ape"), &[ratio, width])?,
            wkv: read_floats(
                checkpoint,
                &format!("{prefix}.wkv.weight"),
                &[width, args.dim],
            )?,
            wgate: read_floats(
                checkpoint,
                &format!("{prefix}.wgate.weight"),
                &[width, args.dim],
            )?,
            norm: read_floats(checkpoint, &format!("{prefix}.norm.weight"), &[head_dim])?,
        })
    }
}

/// `(kv * score.softmax(dim)).sum(dim)` over one channel's rows in f32:
/// `exp(s - max)`, divide by the sequential sum, multiply, sequential sum.
/// A `-inf` score contributes exactly zero.
fn pool_channel(terms: &[(f32, f32)]) -> f32 {
    let max = terms
        .iter()
        .fold(f32::NEG_INFINITY, |acc, (_, score)| acc.max(*score));
    let exps: Vec<f32> = terms.iter().map(|(_, score)| (score - max).exp()).collect();
    let mut total = 0.0_f32;
    for e in &exps {
        total += e;
    }
    let mut pooled = 0.0_f32;
    for ((value, _), e) in terms.iter().zip(exps.iter()) {
        pooled += value * (e / total);
    }
    pooled
}

/// Pools every complete window of `kv` / `score` (the per-token `wkv` and
/// `wgate` outputs): `score + ape`, the ratio-4 overlap transform
/// (model.py:310-316, window 0 sees zero kv with `-inf` score in its
/// overlapped half), softmax over the window rows, weighted sum.
pub fn pool_windows(
    weights: &CompressorWeights,
    kv: &[Vec<f32>],
    score: &[Vec<f32>],
) -> Vec<Vec<f32>> {
    let (ratio, d) = (weights.ratio, weights.head_dim);
    let overlap = ratio == 4;
    let width = if overlap { 2 * d } else { d };
    let ape = |row: usize, channel: usize| weights.ape[row * width + channel];
    let mut rows = Vec::new();
    for window in 0..kv.len() / ratio {
        let mut pooled = Vec::with_capacity(d);
        for channel in 0..d {
            let mut terms: Vec<(f32, f32)> = Vec::with_capacity(2 * ratio);
            if overlap {
                for r in 0..ratio {
                    if window == 0 {
                        terms.push((0.0, f32::NEG_INFINITY));
                    } else {
                        let t = (window - 1) * ratio + r;
                        terms.push((kv[t][channel], score[t][channel] + ape(r, channel)));
                    }
                }
            }
            let offset = if overlap { d } else { 0 };
            for r in 0..ratio {
                let t = window * ratio + r;
                terms.push((
                    kv[t][offset + channel],
                    score[t][offset + channel] + ape(r, offset + channel),
                ));
            }
            pooled.push(pool_channel(&terms));
        }
        rows.push(pooled);
    }
    rows
}

/// `Compressor.forward` at `start_pos == 0` over `xs` (one normalised
/// attention input per token): one finished compressed row per complete
/// window, after `.to(bf16)`, `norm`, RoPE at position `j * ratio`
/// (model.py:341-348) and then either the indexer's Hadamard rotation plus FP4
/// fake-quant (`rotate`) or the FP8 fake-quant of the non-RoPE dims.
pub fn compress_rows(
    weights: &CompressorWeights,
    args: &ModelArgs,
    xs: &[Vec<f32>],
    inv_freqs: &[f32],
    rotate: bool,
    mode: NumericsMode,
) -> Result<Vec<Vec<f32>>, OracleError> {
    let d = weights.head_dim;
    let rope_dim = args.rope_head_dim;
    if d <= rope_dim {
        return Err(OracleError::InvalidConfig {
            field: "head_dim",
            reason: "compressed row must be wider than rope_head_dim",
        });
    }
    let nope = d - rope_dim;
    let width = if weights.ratio == 4 { 2 * d } else { d };
    let covered = xs.len() / weights.ratio * weights.ratio;
    let mut kv = Vec::with_capacity(covered);
    let mut score = Vec::with_capacity(covered);
    for x in &xs[..covered] {
        kv.push(ops::matvec_dense(x, &weights.wkv, width, args.dim)?);
        score.push(ops::matvec_dense(x, &weights.wgate, width, args.dim)?);
    }
    let mut rows = Vec::new();
    for (window, pooled) in pool_windows(weights, &kv, &score).into_iter().enumerate() {
        let rounded: Vec<f32> = pooled.iter().map(|v| ops::bf(mode, *v)).collect();
        let mut row = ops::rms_norm(&rounded, &weights.norm, args.norm_eps, mode);
        ops::apply_rope(
            &mut row[nope..],
            inv_freqs,
            window * weights.ratio,
            false,
            mode,
        );
        if rotate {
            rotate_quant::hadamard_rotate(&mut row, mode)?;
            if mode == NumericsMode::UpstreamQat {
                rotate_quant::fake_quant_fp4(&mut row)?;
            }
        } else if mode == NumericsMode::UpstreamQat {
            formats::fake_quant_fp8(&mut row[..nope], 64);
        }
        rows.push(row);
    }
    Ok(rows)
}

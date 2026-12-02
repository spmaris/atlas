//! `Attention.forward` (model.py:484-543) over a whole token sequence at
//! `start_pos == 0` (prefill), one layer at a time. Query position `p` attends
//! the window rows `max(p - window + 1, 0)..=p` (model.py:255-266), then the
//! compressed rows chosen by the compress top-k (ratio 128: every complete
//! window, model.py:269-277) or by the indexer (ratio 4), in that column order
//! (model.py:512-514). Key order is a function of `p` alone, so a position's
//! output does not depend on the sequence length.
use super::compressor::{self, CompressorWeights};
use super::config::NumericsMode;
use super::error::OracleError;
use super::formats;
use super::indexer::{IndexerQuery, IndexerWeights};
use super::model::{Run, check_compression_geometry, load_fp8, read_floats};
use super::ops::{self, Weight};
use super::summary::Stage;

/// The keys one position attended in one layer: window rows are token
/// positions, compressed rows are compressed-row indices (row `j` pools
/// tokens `j * ratio .. (j + 1) * ratio`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KeySelection {
    pub layer: usize,
    pub position: usize,
    pub window: Vec<usize>,
    pub compressed: Vec<usize>,
}

#[derive(Debug, Clone, Default)]
pub struct LayerRows {
    pub compressed: Vec<Vec<f32>>,
    pub indexer: Vec<Vec<f32>>,
}

pub(crate) struct SequenceAttention {
    pub outputs: Vec<Vec<f32>>,
    pub selections: Vec<KeySelection>,
    pub rows: LayerRows,
}

struct Weights {
    sink: Vec<f32>,
    wq_a: Weight,
    q_norm: Vec<f32>,
    wq_b: Weight,
    wkv: Weight,
    kv_norm: Vec<f32>,
    wo_a: Weight,
    wo_b: Weight,
}

fn load_weights(run: &Run<'_>, prefix: &str) -> Result<Weights, OracleError> {
    let (ck, args) = (run.checkpoint, run.args);
    let heads = args.n_heads;
    Ok(Weights {
        sink: read_floats(ck, &format!("{prefix}.attn_sink"), &[heads])?,
        wq_a: load_fp8(ck, &format!("{prefix}.wq_a"), args.q_lora_rank, args.dim)?,
        q_norm: read_floats(ck, &format!("{prefix}.q_norm.weight"), &[args.q_lora_rank])?,
        wq_b: load_fp8(
            ck,
            &format!("{prefix}.wq_b"),
            heads * args.head_dim,
            args.q_lora_rank,
        )?,
        wkv: load_fp8(ck, &format!("{prefix}.wkv"), args.head_dim, args.dim)?,
        kv_norm: read_floats(ck, &format!("{prefix}.kv_norm.weight"), &[args.head_dim])?,
        wo_a: load_fp8(
            ck,
            &format!("{prefix}.wo_a"),
            args.o_groups * args.o_lora_rank,
            heads * args.head_dim / args.o_groups,
        )?,
        wo_b: load_fp8(
            ck,
            &format!("{prefix}.wo_b"),
            args.dim,
            args.o_groups * args.o_lora_rank,
        )?,
    })
}

fn window_keys(window: usize, position: usize) -> Vec<usize> {
    (position.saturating_sub(window - 1)..=position).collect()
}

pub(crate) fn attention_sequence(
    run: &Run<'_>,
    layer: usize,
    xs: &[Vec<f32>],
    stages: &mut [Vec<Stage>],
) -> Result<SequenceAttention, OracleError> {
    let (ck, args, mode) = (run.checkpoint, run.args, run.mode);
    let prefix = format!("layers.{layer}.attn");
    let (heads, head_dim, rope_dim) = (args.n_heads, args.head_dim, args.rope_head_dim);
    let nope_dim = head_dim - rope_dim;
    let ratio = args.compress_ratios[layer];
    if args.window_size == 0 {
        return Err(OracleError::InvalidConfig {
            field: "window_size",
            reason: "must be positive",
        });
    }
    check_compression_geometry(ck, args, layer, ratio)?;
    let weights = load_weights(run, &prefix)?;

    // model.py:475-482.
    let (original_seq_len, rope_theta) = if ratio != 0 {
        (args.original_seq_len, args.compress_rope_theta)
    } else {
        (0, args.rope_theta)
    };
    let inv_freqs = ops::rope_inv_freqs(
        rope_dim,
        original_seq_len,
        rope_theta,
        args.rope_factor,
        args.beta_fast,
        args.beta_slow,
    );

    let mut qrs = Vec::with_capacity(xs.len());
    let mut qs = Vec::with_capacity(xs.len());
    let mut kvs = Vec::with_capacity(xs.len());
    for (position, x) in xs.iter().enumerate() {
        let qr = ops::rms_norm(
            &ops::linear(x, &weights.wq_a, mode)?,
            &weights.q_norm,
            args.norm_eps,
            mode,
        );
        let mut q = ops::linear(&qr, &weights.wq_b, mode)?;
        for head in q.chunks_mut(head_dim) {
            ops::head_rms_inplace(head, args.norm_eps, mode);
            ops::apply_rope(&mut head[nope_dim..], &inv_freqs, position, false, mode);
        }
        let mut kv = ops::rms_norm(
            &ops::linear(x, &weights.wkv, mode)?,
            &weights.kv_norm,
            args.norm_eps,
            mode,
        );
        ops::apply_rope(&mut kv[nope_dim..], &inv_freqs, position, false, mode);
        if mode == NumericsMode::UpstreamQat {
            formats::fake_quant_fp8(&mut kv[..nope_dim], 64);
        }
        stages[position].push(Stage::tensor(
            format!("layer_{layer}_attn_q"),
            vec![heads, head_dim],
            q.clone(),
        ));
        stages[position].push(Stage::tensor(
            format!("layer_{layer}_attn_kv"),
            vec![head_dim],
            kv.clone(),
        ));
        qrs.push(qr);
        qs.push(q);
        kvs.push(kv);
    }

    let mut rows = LayerRows::default();
    let mut indexer = None;
    if ratio != 0 {
        let weights =
            CompressorWeights::load(ck, args, &format!("{prefix}.compressor"), ratio, head_dim)?;
        rows.compressed = compressor::compress_rows(&weights, args, xs, &inv_freqs, false, mode)?;
        if ratio == 4 {
            let loaded = IndexerWeights::load(ck, args, layer)?;
            rows.indexer =
                compressor::compress_rows(&loaded.compressor, args, xs, &inv_freqs, true, mode)?;
            indexer = Some(loaded);
        }
    }

    let scale = (head_dim as f64).powf(-0.5) as f32;
    let mut outputs = Vec::with_capacity(xs.len());
    let mut selections = Vec::with_capacity(xs.len());
    for position in 0..xs.len() {
        let window = window_keys(args.window_size, position);
        let compressed = match &indexer {
            Some(indexer) => {
                let scores = indexer.scores(
                    args,
                    &IndexerQuery {
                        x: &xs[position],
                        qr: &qrs[position],
                        position,
                    },
                    &rows.indexer,
                    &inv_freqs,
                    mode,
                )?;
                let selected = IndexerWeights::top_k(args, &scores);
                if !scores.is_empty() {
                    stages[position].push(Stage::tensor(
                        format!("layer_{layer}_indexer_scores"),
                        vec![scores.len()],
                        scores,
                    ));
                }
                selected
            }
            None if ratio != 0 => (0..(position + 1) / ratio).collect(),
            None => Vec::new(),
        };
        let plan = ops::key_plan(args.window_size, ratio, position + 1, args.index_topk);
        if window.len() != plan.window_keys || compressed.len() != plan.compressed_keys {
            return Err(OracleError::SequenceKeyCount {
                layer,
                position,
                expected: plan.window_keys + plan.compressed_keys,
                found: window.len() + compressed.len(),
            });
        }
        let mut keys: Vec<&[f32]> = window.iter().map(|t| kvs[*t].as_slice()).collect();
        keys.extend(compressed.iter().map(|j| rows.compressed[*j].as_slice()));

        let mut o = Vec::with_capacity(heads * head_dim);
        for (head, q_head) in qs[position].chunks(head_dim).enumerate() {
            let mut o_head =
                ops::sink_attention_head(q_head, &keys, weights.sink[head], scale, mode);
            // model.py:534
            ops::apply_rope(&mut o_head[nope_dim..], &inv_freqs, position, true, mode);
            o.extend(o_head);
        }
        let latent = ops::grouped_wo_a(&o, &weights.wo_a, args.o_groups, args.o_lora_rank, mode)?;
        outputs.push(ops::linear(&latent, &weights.wo_b, mode)?);
        selections.push(KeySelection {
            layer,
            position,
            window,
            compressed,
        });
    }
    Ok(SequenceAttention {
        outputs,
        selections,
        rows,
    })
}

pub(crate) fn rows_stage(name: String, rows: &[Vec<f32>]) -> Option<Stage> {
    let width = rows.first()?.len();
    Some(Stage::tensor(
        name,
        vec![rows.len(), width],
        rows.iter().flatten().copied().collect(),
    ))
}

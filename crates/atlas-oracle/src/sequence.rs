//! Full-sequence DeepSeek-V4-Flash reference: `Transformer.forward`
//! (model.py:801-809) over tokens `t_0..t_{n-1}` at `start_pos == 0`, one
//! stage record set per position. Naive recomputation: no cache, no state
//! kept between calls; every layer is computed for all positions before the
//! next layer starts, and attention for position `p` reads only the rows of
//! positions `0..=p` (see `attention_sequence`). Per-position arithmetic is
//! the same code as `model::forward`, so one token reproduces it bit for bit.
use std::collections::BTreeMap;

use super::attention_sequence::{KeySelection, attention_sequence, rows_stage};
use super::config::{ModelArgs, NumericsMode};
use super::error::OracleError;
use super::model::{ForwardOutput, Run, decode_float_tensor, moe_pos0, read_floats};
use super::ops::{self, HcParams};
use super::safetensors::Checkpoint;
use super::summary::{Stage, StageValue};

#[derive(Debug, Clone)]
pub struct ForwardSequenceOptions {
    pub tokens: Vec<u32>,
    pub layers: usize,
    pub numerics: NumericsMode,
    pub pin_routing: BTreeMap<usize, Vec<usize>>,
}

#[derive(Debug, Clone)]
pub struct SequenceOutput {
    pub numerics: NumericsMode,
    pub layers: usize,
    pub positions: Vec<ForwardOutput>,
    pub selections: Vec<Vec<KeySelection>>,
    pub sequence_stages: Vec<Stage>,
}

struct SiteWeights {
    hc_fn: Vec<f32>,
    hc_base: Vec<f32>,
    hc_scale: Vec<f32>,
    norm: Vec<f32>,
}

fn load_site(
    checkpoint: &Checkpoint,
    args: &ModelArgs,
    layer: usize,
    label: &str,
    norm: &str,
) -> Result<SiteWeights, OracleError> {
    let prefix = format!("layers.{layer}");
    Ok(SiteWeights {
        hc_fn: read_floats(
            checkpoint,
            &format!("{prefix}.hc_{label}_fn"),
            &[args.mix_hc(), args.hc_mult * args.dim],
        )?,
        hc_base: read_floats(
            checkpoint,
            &format!("{prefix}.hc_{label}_base"),
            &[args.mix_hc()],
        )?,
        hc_scale: read_floats(checkpoint, &format!("{prefix}.hc_{label}_scale"), &[3])?,
        norm: read_floats(checkpoint, &format!("{prefix}.{norm}.weight"), &[args.dim])?,
    })
}

struct Pending {
    residual: Vec<f32>,
    post: Vec<f32>,
    comb: Vec<f32>,
}

fn pre_site(
    run: &Run<'_>,
    site: &SiteWeights,
    layer: usize,
    label: &str,
    norm: &str,
    streams: Vec<Vec<f32>>,
    stages: &mut [Vec<Stage>],
) -> Result<(Vec<Vec<f32>>, Vec<Pending>), OracleError> {
    let (args, mode) = (run.args, run.mode);
    let mut normed = Vec::with_capacity(streams.len());
    let mut pending = Vec::with_capacity(streams.len());
    for (position, residual) in streams.into_iter().enumerate() {
        let (mixed, coeffs) = ops::hc_pre(
            &residual,
            &site.hc_fn,
            &site.hc_scale,
            &site.hc_base,
            &run.hc,
            mode,
        )?;
        stages[position].push(Stage::tensor(
            format!("layer_{layer}_hc_{label}_pre"),
            vec![args.dim],
            mixed.clone(),
        ));
        let x = ops::rms_norm(&mixed, &site.norm, args.norm_eps, mode);
        stages[position].push(Stage::tensor(
            format!("layer_{layer}_{norm}"),
            vec![args.dim],
            x.clone(),
        ));
        normed.push(x);
        pending.push(Pending {
            residual,
            post: coeffs.post,
            comb: coeffs.comb,
        });
    }
    Ok((normed, pending))
}

fn post_site(
    run: &Run<'_>,
    layer: usize,
    label: &str,
    sublayer: &[Vec<f32>],
    pending: Vec<Pending>,
    stages: &mut [Vec<Stage>],
) -> Vec<Vec<f32>> {
    let args = run.args;
    let mut streams = Vec::with_capacity(pending.len());
    for (position, pend) in pending.into_iter().enumerate() {
        let out = ops::hc_post(
            &sublayer[position],
            &pend.residual,
            &pend.post,
            &pend.comb,
            args.hc_mult,
            run.mode,
        );
        stages[position].push(Stage::tensor(
            format!("layer_{layer}_hc_{label}_post"),
            vec![args.hc_mult, args.dim],
            out.clone(),
        ));
        streams.push(out);
    }
    streams
}

pub fn forward_sequence(
    checkpoint: &Checkpoint,
    args: &ModelArgs,
    options: &ForwardSequenceOptions,
) -> Result<SequenceOutput, OracleError> {
    args.validate()?;
    if options.tokens.is_empty() {
        return Err(OracleError::EmptySequence);
    }
    for token in &options.tokens {
        if *token as usize >= args.vocab_size {
            return Err(OracleError::InvalidToken {
                token: *token,
                vocab_size: args.vocab_size,
            });
        }
    }
    if options.layers == 0 || options.layers > args.n_layers {
        return Err(OracleError::InvalidConfig {
            field: "layers",
            reason: "layer count must be in 1..=n_layers",
        });
    }
    if options
        .pin_routing
        .keys()
        .any(|layer| *layer >= options.layers)
    {
        return Err(OracleError::InvalidRouting {
            reason: "pinned layer lies outside the executed layers",
        });
    }
    let (mode, dim, count) = (options.numerics, args.dim, options.tokens.len());
    let mut stages: Vec<Vec<Stage>> = (0..count).map(|_| Vec::new()).collect();

    checkpoint.expect("embed.weight", &["BF16"], &[args.vocab_size, dim])?;
    let mut streams: Vec<Vec<f32>> = Vec::with_capacity(count);
    for (position, token) in options.tokens.iter().enumerate() {
        let bytes = checkpoint.read(
            "embed.weight",
            u64::from(*token) * (dim * 2) as u64,
            dim * 2,
        )?;
        let embedding = decode_float_tensor("BF16", &bytes);
        let mut expanded = Vec::with_capacity(args.hc_mult * dim);
        for _ in 0..args.hc_mult {
            expanded.extend_from_slice(&embedding);
        }
        stages[position].push(Stage::tensor("embed".to_owned(), vec![dim], embedding));
        streams.push(expanded);
    }

    let hc = HcParams {
        hc: args.hc_mult,
        dim,
        sinkhorn_iters: args.hc_sinkhorn_iters,
        norm_eps: args.norm_eps,
        eps: args.hc_eps,
    };
    let runs: Vec<Run<'_>> = options
        .tokens
        .iter()
        .map(|token| Run {
            checkpoint,
            args,
            mode,
            token: *token,
            pins: &options.pin_routing,
            hc,
        })
        .collect();
    let mut selections: Vec<Vec<KeySelection>> = (0..count).map(|_| Vec::new()).collect();
    let mut sequence_stages = Vec::new();

    for layer in 0..options.layers {
        let attn_site = load_site(checkpoint, args, layer, "attn", "attn_norm")?;
        let (normed, pending) = pre_site(
            &runs[0],
            &attn_site,
            layer,
            "attn",
            "attn_norm",
            streams,
            &mut stages,
        )?;
        let attention = attention_sequence(&runs[0], layer, &normed, &mut stages)?;
        for (position, out) in attention.outputs.iter().enumerate() {
            stages[position].push(Stage::tensor(
                format!("layer_{layer}_attn_out"),
                vec![dim],
                out.clone(),
            ));
        }
        for selection in attention.selections {
            let position = selection.position;
            selections[position].push(selection);
        }
        if let Some(stage) = rows_stage(
            format!("layer_{layer}_attn_compressed_kv"),
            &attention.rows.compressed,
        ) {
            sequence_stages.push(stage);
        }
        if let Some(stage) = rows_stage(
            format!("layer_{layer}_attn_indexer_kv"),
            &attention.rows.indexer,
        ) {
            sequence_stages.push(stage);
        }
        let streams_after_attn = post_site(
            &runs[0],
            layer,
            "attn",
            &attention.outputs,
            pending,
            &mut stages,
        );

        let ffn_site = load_site(checkpoint, args, layer, "ffn", "ffn_norm")?;
        let (normed, pending) = pre_site(
            &runs[0],
            &ffn_site,
            layer,
            "ffn",
            "ffn_norm",
            streams_after_attn,
            &mut stages,
        )?;
        let mut ffn_outputs = Vec::with_capacity(count);
        for (position, x) in normed.iter().enumerate() {
            ffn_outputs.push(moe_pos0(&runs[position], layer, x, &mut stages[position])?);
        }
        streams = post_site(&runs[0], layer, "ffn", &ffn_outputs, pending, &mut stages);
    }

    // hc_head -> final norm -> head (model.py:808, 715-735).
    let hc_dim = args.hc_mult * dim;
    let head_fn = read_floats(checkpoint, "hc_head_fn", &[args.hc_mult, hc_dim])?;
    let head_base = read_floats(checkpoint, "hc_head_base", &[args.hc_mult])?;
    let head_scale = read_floats(checkpoint, "hc_head_scale", &[1])?;
    let norm = read_floats(checkpoint, "norm.weight", &[dim])?;
    let mut finals = Vec::with_capacity(count);
    for (position, residual) in streams.iter().enumerate() {
        let collapsed = ops::hc_head(residual, &head_fn, &head_scale, &head_base, &hc, mode)?;
        stages[position].push(Stage::tensor(
            "hc_head".to_owned(),
            vec![dim],
            collapsed.clone(),
        ));
        let normed = ops::rms_norm(&collapsed, &norm, args.norm_eps, mode);
        stages[position].push(Stage::tensor(
            "final_norm".to_owned(),
            vec![dim],
            normed.clone(),
        ));
        finals.push(normed);
    }

    // The head is read once, in chunks, for all positions.
    checkpoint.expect("head.weight", &["BF16"], &[args.vocab_size, dim])?;
    let mut logits: Vec<Vec<f32>> = (0..count)
        .map(|_| Vec::with_capacity(args.vocab_size))
        .collect();
    const HEAD_CHUNK_ROWS: usize = 1024;
    let mut row = 0;
    while row < args.vocab_size {
        let rows = HEAD_CHUNK_ROWS.min(args.vocab_size - row);
        let bytes = checkpoint.read("head.weight", (row * dim * 2) as u64, rows * dim * 2)?;
        let weights = decode_float_tensor("BF16", &bytes);
        for (position, normed) in finals.iter().enumerate() {
            for r in 0..rows {
                logits[position].push(ops::dot_blocked(&weights[r * dim..(r + 1) * dim], normed));
            }
        }
        row += rows;
    }

    let mut positions = Vec::with_capacity(count);
    for ((position, mut position_stages), position_logits) in
        stages.into_iter().enumerate().zip(logits)
    {
        position_stages.push(Stage::tensor(
            "logits".to_owned(),
            vec![args.vocab_size],
            position_logits.clone(),
        ));
        // Argmax, ties to the lower token id.
        let mut best = 0_usize;
        for (id, value) in position_logits.iter().enumerate() {
            if *value > position_logits[best] {
                best = id;
            }
        }
        let selected_token = best as u32;
        position_stages.push(Stage {
            name: "selected_token".to_owned(),
            value: StageValue::Token(selected_token),
        });
        positions.push(ForwardOutput {
            numerics: mode,
            token: options.tokens[position],
            layers: options.layers,
            stages: position_stages,
            logits: position_logits,
            selected_token,
        });
    }
    Ok(SequenceOutput {
        numerics: mode,
        layers: options.layers,
        positions,
        selections,
        sequence_stages,
    })
}

#[cfg(test)]
mod tests;

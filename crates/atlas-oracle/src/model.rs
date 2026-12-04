//! Scope: one token at `start_pos == 0`; anything else is refused. MTP is not
//! part of `Transformer.forward` and is not translated. With
//! `layers < n_layers` the stack stops early and then still applies
//! `hc_head`, the final norm and the head: those logits are DIAGNOSTIC-ONLY.
//!
//! # Rounding points
//!
//! "Qat" columns apply under `NumericsMode::UpstreamQat`; `NumericsMode::F32`
//! never quantises activations and never rounds to BF16 (exact f32 weight
//! dequantisation, f32 compute and accumulation in the order documented in
//! `ops.rs`).
//!
//! | Stage | Op | dtype in -> out (Qat) | act_quant (Qat) | Citation |
//! |---|---|---|---|---|
//! | embed | `F.embedding` | bf16 -> bf16 | no | model.py:101 |
//! | stream expand | `unsqueeze(2).repeat(hc_mult)` | bf16 -> bf16 | no | model.py:805 |
//! | hc_pre | flatten, `x.float()`, `rsqrt(mean(x^2)+eps)`, `F.linear(x, hc_fn)` (f32), Sinkhorn split (f32), `sum(pre * x)` then `.to(bf16)` | f32 -> bf16 (`y`); `post`, `comb` stay f32 | no | model.py:673-681, kernel.py:371-427 |
//! | attn_norm / ffn_norm | `RMSNorm`: `float`, `x * rsqrt`, `weight(f32) * x`, `.to(bf16)` | bf16 -> bf16 | no | model.py:191-196 |
//! | wq_a | `linear` -> `act_quant` + `fp8_gemm` | bf16 -> fp8 -> bf16 | yes, 1x128 UE8M0 | model.py:116-118 |
//! | q_norm | `RMSNorm` | bf16 -> bf16 | no | model.py:496 |
//! | wq_b | `linear` -> `act_quant` + `fp8_gemm` | bf16 -> fp8 -> bf16 | yes | model.py:497 |
//! | q per-head rsqrt | `q.square()`, `.mean(-1)`, `+ eps`, `rsqrt`, `q *=` (each torch op rounds to bf16) | bf16 -> bf16 | no | model.py:498 |
//! | q RoPE (last 64) | complex multiply in f32, `y.copy_` | bf16 -> f32 -> bf16 | no | model.py:232-244, 499 |
//! | wkv | `linear` -> `act_quant` + `fp8_gemm` | bf16 -> fp8 -> bf16 | yes | model.py:502 |
//! | kv_norm | `RMSNorm` | bf16 -> bf16 | no | model.py:503 |
//! | kv RoPE | as q | bf16 -> bf16 | no | model.py:504 |
//! | kv non-RoPE fake-quant | `act_quant(kv[..., :-rd], 64, inplace=True)`: quantise to E4M3 and dequantise back to bf16 | bf16 -> bf16 | yes, 1x64 fused | model.py:506, kernel.py inplace branch |
//! | key plan | window + compressor + indexer key count at pos 0 | - | - | model.py:507-533, 262-276, 316-377, 402-433 |
//! | sparse_attn | scores f32 (`q.kv * scale`), softmax with sink slot f32, probabilities cast to bf16, `o` bf16 | bf16 -> bf16 | no | kernel.py sparse_attn_kernel |
//! | o inverse RoPE | conjugate multiply | bf16 -> bf16 | no | model.py:534 |
//! | wo_a | `einsum("bsgd,grd->bsgr", o, wo_a)` with `wo_a` dequantised to bf16 by convert.py | bf16 -> bf16 | NO (maintainer-flagged) | model.py:462, 537-541, convert.py:137-141 |
//! | wo_b | `RowParallelLinear`: `linear` -> `act_quant` + `fp8_gemm`, `type_as` | bf16 -> bf16 | yes | model.py:173-180, 542 |
//! | hc_post | `post * x + sum(comb * residual)` then `type_as(x)` | f32 -> bf16 | no | model.py:683-686 |
//! | Gate logits | `linear(x.float(), weight.float())` | f32 -> f32 | no (f32 weight) | model.py:565 |
//! | Gate scores | `softplus` + `sqrt` (or sigmoid / softmax), bias for selection only | f32 | no | model.py:566-579 |
//! | Gate weights | gather unbiased, sum-normalise (not softmax), `* route_scale` | f32 | no | model.py:580-583 |
//! | expert w1, w3 | `linear` (fp4 weights): `act_quant` + `fp4_gemm`, then `.float()` | bf16 -> fp8 -> bf16 -> f32 | yes | model.py:598-599 |
//! | expert SwiGLU | clamp (gate upper-only, up symmetric), `silu(gate) * up`, `* weight` | f32 | no | model.py:600-605 |
//! | expert w2 | `x.to(bf16)` then `linear`: `act_quant` + `fp4_gemm` | f32 -> bf16 -> fp8 -> bf16 | yes | model.py:606 |
//! | routed accumulate | `y[idx] += expert(...)` per expert in ascending id order | f32 += bf16 | no | model.py:635-640 |
//! | shared expert | same `Expert` pipeline with fp8 weights, no routing weight | bf16 -> bf16 | yes | model.py:627, 643 |
//! | MoE output | `y += shared`, `y.type_as(x)` | f32 -> bf16 | no | model.py:643-644 |
//! | hc_head | sigmoid mix, weighted sum, `.to(bf16)` | f32 -> bf16 | no | model.py:728-735 |
//! | final norm | `RMSNorm` | bf16 -> bf16 | no | model.py:721 |
//! | head | `F.linear(x.float(), weight(f32))` | f32 -> f32 | no | model.py:715-716 |
//!
//! # Emulation limits (cannot be reproduced bit-exactly from scalar code)
//!
//! * Accumulation order inside torch/cuBLAS BF16 and f32 GEMMs and reductions
//!   (`einsum` for `wo_a`, `F.linear`, `mean`, `sum`) is hardware and library
//!   dependent. The oracle uses one fixed documented order (see `ops.rs`).
//! * FP8/FP4 tensor-core accumulation inside a K block is emulated as a
//!   sequential f32 sum; products of FP8 operands are exact in f32.
//! * `rsqrtf`, `expf`, `log1pf`, `sinf`/`cosf` ulp differences between the GPU
//!   and the Rust `libm`.
//! * The `fp8_max_inv` literal printed by the tilelang code generator
//!   (`formats.rs`).
//! * Tie handling of `torch.topk` is unspecified; the oracle selects the lower
//!   expert id, as the Atlas contract requires.
use std::collections::BTreeMap;

use super::config::{ModelArgs, NumericsMode};
use super::error::OracleError;
use super::ops::{self, HcParams};
use super::safetensors::Checkpoint;
use super::summary::{Stage, StageValue};

mod attention;
mod loading;
mod moe;
mod support;

use attention::attention_pos0;
pub use attention::{AttentionStages, attention_stages};
pub(crate) use loading::{check_compression_geometry, decode_float_tensor, load_fp8, read_floats};
pub(crate) use moe::moe_pos0;
pub use support::{
    Layer0AttentionSite, head_collapse_of_embedding, layer0_attention_site, layer0_attn_norm_input,
};

#[derive(Debug, Clone)]
pub struct ForwardOptions {
    pub token: u32,
    pub position: usize,
    pub layers: usize,
    pub numerics: NumericsMode,
    /// Teacher-forced expert ids per layer; weights still come from the
    /// oracle's own scores at those ids.
    pub pin_routing: BTreeMap<usize, Vec<usize>>,
}

#[derive(Debug, Clone)]
pub struct ForwardOutput {
    pub numerics: NumericsMode,
    pub token: u32,
    pub layers: usize,
    pub stages: Vec<Stage>,
    pub logits: Vec<f32>,
    pub selected_token: u32,
}

impl ForwardOutput {
    pub fn stage(&self, name: &str) -> Option<&Stage> {
        self.stages.iter().find(|stage| stage.name == name)
    }

    fn routing(&self, layer: usize) -> Option<(&[usize], &[f32], &[f32])> {
        match self.stage(&format!("layer_{layer}_routing")) {
            Some(Stage {
                value:
                    StageValue::Routing {
                        ids,
                        scores,
                        weights,
                    },
                ..
            }) => Some((ids, scores, weights)),
            _ => None,
        }
    }

    pub fn routing_ids(&self, layer: usize) -> Option<&[usize]> {
        self.routing(layer).map(|(ids, _, _)| ids)
    }

    pub fn routing_scores(&self, layer: usize) -> Option<&[f32]> {
        self.routing(layer).map(|(_, scores, _)| scores)
    }

    pub fn routing_weights(&self, layer: usize) -> Option<&[f32]> {
        self.routing(layer).map(|(_, _, weights)| weights)
    }

    /// The `count` largest logits, ties toward the lower token id.
    pub fn top_logits(&self, count: usize) -> Vec<(usize, f32)> {
        let mut order: Vec<usize> = (0..self.logits.len()).collect();
        order.sort_by(|a, b| {
            self.logits[*b]
                .total_cmp(&self.logits[*a])
                .then_with(|| a.cmp(b))
        });
        order.truncate(count);
        order.into_iter().map(|id| (id, self.logits[id])).collect()
    }
}

pub fn load_model_args(checkpoint: &Checkpoint) -> Result<ModelArgs, OracleError> {
    let path = checkpoint.root().join("inference").join("config.json");
    match std::fs::read_to_string(path) {
        Ok(text) => ModelArgs::from_json_str(&text),
        Err(error) => Err(OracleError::io("read model config", &error)),
    }
}

pub(crate) struct Run<'a> {
    pub(crate) checkpoint: &'a Checkpoint,
    pub(crate) args: &'a ModelArgs,
    pub(crate) mode: NumericsMode,
    pub(crate) token: u32,
    pub(crate) pins: &'a BTreeMap<usize, Vec<usize>>,
    pub(crate) hc: HcParams,
}

struct Site<'a> {
    label: &'a str,
    hc_fn: &'a str,
    hc_base: &'a str,
    hc_scale: &'a str,
    norm: &'a str,
}

fn run_layer(
    run: &Run<'_>,
    layer: usize,
    streams: Vec<f32>,
    stages: &mut Vec<Stage>,
) -> Result<Vec<f32>, OracleError> {
    let (ck, args, mode) = (run.checkpoint, run.args, run.mode);
    let prefix = format!("layers.{layer}");
    let mix_hc = args.mix_hc();
    let hc_dim = args.hc_mult * args.dim;
    let mut streams = streams;
    for (index, site) in [
        Site {
            label: "attn",
            hc_fn: "hc_attn_fn",
            hc_base: "hc_attn_base",
            hc_scale: "hc_attn_scale",
            norm: "attn_norm",
        },
        Site {
            label: "ffn",
            hc_fn: "hc_ffn_fn",
            hc_base: "hc_ffn_base",
            hc_scale: "hc_ffn_scale",
            norm: "ffn_norm",
        },
    ]
    .iter()
    .enumerate()
    {
        let hc_fn = read_floats(ck, &format!("{prefix}.{}", site.hc_fn), &[mix_hc, hc_dim])?;
        let hc_base = read_floats(ck, &format!("{prefix}.{}", site.hc_base), &[mix_hc])?;
        let hc_scale = read_floats(ck, &format!("{prefix}.{}", site.hc_scale), &[3])?;
        let norm = read_floats(ck, &format!("{prefix}.{}.weight", site.norm), &[args.dim])?;
        let residual = streams;
        let (mixed, coeffs) = ops::hc_pre(&residual, &hc_fn, &hc_scale, &hc_base, &run.hc, mode)?;
        stages.push(Stage::tensor(
            format!("layer_{layer}_hc_{}_pre", site.label),
            vec![args.dim],
            mixed.clone(),
        ));
        let normed = ops::rms_norm(&mixed, &norm, args.norm_eps, mode);
        stages.push(Stage::tensor(
            format!("layer_{layer}_{}", site.norm),
            vec![args.dim],
            normed.clone(),
        ));
        let sublayer = if index == 0 {
            let out = attention_pos0(run, layer, &normed, stages)?;
            stages.push(Stage::tensor(
                format!("layer_{layer}_attn_out"),
                vec![args.dim],
                out.clone(),
            ));
            out
        } else {
            moe_pos0(run, layer, &normed, stages)?
        };
        streams = ops::hc_post(
            &sublayer,
            &residual,
            &coeffs.post,
            &coeffs.comb,
            args.hc_mult,
            mode,
        );
        stages.push(Stage::tensor(
            format!("layer_{layer}_hc_{}_post", site.label),
            vec![args.hc_mult, args.dim],
            streams.clone(),
        ));
    }
    Ok(streams)
}

pub fn forward(
    checkpoint: &Checkpoint,
    args: &ModelArgs,
    options: &ForwardOptions,
) -> Result<ForwardOutput, OracleError> {
    args.validate()?;
    if options.position != 0 {
        return Err(OracleError::UnsupportedPosition {
            position: options.position,
        });
    }
    if options.token as usize >= args.vocab_size {
        return Err(OracleError::InvalidToken {
            token: options.token,
            vocab_size: args.vocab_size,
        });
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
    let mode = options.numerics;
    let dim = args.dim;
    let mut stages: Vec<Stage> = Vec::new();

    // Embedding (BF16 table; model.py:96-105) and stream expansion (:805).
    checkpoint.expect("embed.weight", &["BF16"], &[args.vocab_size, dim])?;
    let row_bytes = dim * 2;
    let bytes = checkpoint.read(
        "embed.weight",
        u64::from(options.token) * row_bytes as u64,
        row_bytes,
    )?;
    let embedding = decode_float_tensor("BF16", &bytes);
    stages.push(Stage::tensor(
        "embed".to_owned(),
        vec![dim],
        embedding.clone(),
    ));
    let mut streams = Vec::with_capacity(args.hc_mult * dim);
    for _ in 0..args.hc_mult {
        streams.extend_from_slice(&embedding);
    }

    let hc = HcParams {
        hc: args.hc_mult,
        dim,
        sinkhorn_iters: args.hc_sinkhorn_iters,
        norm_eps: args.norm_eps,
        eps: args.hc_eps,
    };
    let run = Run {
        checkpoint,
        args,
        mode,
        token: options.token,
        pins: &options.pin_routing,
        hc,
    };
    for layer in 0..options.layers {
        streams = run_layer(&run, layer, streams, &mut stages)?;
    }

    // hc_head -> final norm -> head (model.py:808, 715-726, 728-735).
    let hc_dim = args.hc_mult * dim;
    let head_fn = read_floats(checkpoint, "hc_head_fn", &[args.hc_mult, hc_dim])?;
    let head_base = read_floats(checkpoint, "hc_head_base", &[args.hc_mult])?;
    let head_scale = read_floats(checkpoint, "hc_head_scale", &[1])?;
    let collapsed = ops::hc_head(&streams, &head_fn, &head_scale, &head_base, &hc, mode)?;
    stages.push(Stage::tensor(
        "hc_head".to_owned(),
        vec![dim],
        collapsed.clone(),
    ));
    let norm = read_floats(checkpoint, "norm.weight", &[dim])?;
    let normed = ops::rms_norm(&collapsed, &norm, args.norm_eps, mode);
    stages.push(Stage::tensor(
        "final_norm".to_owned(),
        vec![dim],
        normed.clone(),
    ));

    checkpoint.expect("head.weight", &["BF16"], &[args.vocab_size, dim])?;
    let mut logits = Vec::with_capacity(args.vocab_size);
    const HEAD_CHUNK_ROWS: usize = 1024;
    let mut row = 0;
    while row < args.vocab_size {
        let rows = HEAD_CHUNK_ROWS.min(args.vocab_size - row);
        let bytes = checkpoint.read("head.weight", (row * dim * 2) as u64, rows * dim * 2)?;
        let weights = decode_float_tensor("BF16", &bytes);
        for r in 0..rows {
            logits.push(ops::dot_blocked(&weights[r * dim..(r + 1) * dim], &normed));
        }
        row += rows;
    }
    stages.push(Stage::tensor(
        "logits".to_owned(),
        vec![args.vocab_size],
        logits.clone(),
    ));

    // Argmax, ties to the lower token id.
    let mut best = 0_usize;
    for (id, value) in logits.iter().enumerate() {
        if *value > logits[best] {
            best = id;
        }
    }
    let selected_token = best as u32;
    stages.push(Stage {
        name: "selected_token".to_owned(),
        value: StageValue::Token(selected_token),
    });

    Ok(ForwardOutput {
        numerics: mode,
        token: options.token,
        layers: options.layers,
        stages,
        logits,
        selected_token,
    })
}

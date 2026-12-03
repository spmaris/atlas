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
use super::formats::{self, bf16_to_f32};
use super::ops::{self, GateParams, HcParams, Weight};
use super::safetensors::Checkpoint;
use super::summary::{Stage, StageValue};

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

pub(crate) fn decode_float_tensor(dtype: &str, bytes: &[u8]) -> Vec<f32> {
    if dtype == "BF16" {
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| bf16_to_f32(u16::from_le_bytes([b[0], b[1]])))
            .collect()
    } else {
        let (chunks, _) = bytes.as_chunks::<4>();
        chunks.iter().map(|b| f32::from_le_bytes(*b)).collect()
    }
}

pub(crate) fn read_floats(
    checkpoint: &Checkpoint,
    name: &str,
    shape: &[usize],
) -> Result<Vec<f32>, OracleError> {
    let dtype = checkpoint
        .expect(name, &["F32", "BF16"], shape)?
        .dtype
        .clone();
    let bytes = checkpoint.read_all(name)?;
    Ok(decode_float_tensor(&dtype, &bytes))
}

pub(crate) fn load_fp8(
    checkpoint: &Checkpoint,
    prefix: &str,
    out: usize,
    inp: usize,
) -> Result<Weight, OracleError> {
    let weight_name = format!("{prefix}.weight");
    let scale_name = format!("{prefix}.scale");
    checkpoint.expect(&weight_name, &["F8_E4M3"], &[out, inp])?;
    checkpoint.expect(
        &scale_name,
        &["F8_E8M0"],
        &[out.div_ceil(128), inp.div_ceil(128)],
    )?;
    Ok(Weight::Fp8 {
        out,
        inp,
        codes: checkpoint.read_all(&weight_name)?,
        scales: checkpoint.read_all(&scale_name)?,
    })
}

fn load_fp4(
    checkpoint: &Checkpoint,
    prefix: &str,
    out: usize,
    inp: usize,
) -> Result<Weight, OracleError> {
    let weight_name = format!("{prefix}.weight");
    let scale_name = format!("{prefix}.scale");
    checkpoint.expect(&weight_name, &["I8"], &[out, inp / 2])?;
    checkpoint.expect(&scale_name, &["F8_E8M0"], &[out, inp / 32])?;
    Ok(Weight::Fp4 {
        out,
        inp,
        packed: checkpoint.read_all(&weight_name)?,
        scales: checkpoint.read_all(&scale_name)?,
    })
}

pub(crate) fn check_compression_geometry(
    checkpoint: &Checkpoint,
    args: &ModelArgs,
    layer: usize,
    ratio: usize,
) -> Result<(), OracleError> {
    if ratio == 0 {
        return Ok(());
    }
    let coff = if ratio == 4 { 2 } else { 1 };
    let compressor = |prefix: &str, head_dim: usize| -> Result<(), OracleError> {
        checkpoint.expect(
            &format!("{prefix}.ape"),
            &["F32", "BF16"],
            &[ratio, coff * head_dim],
        )?;
        for projection in ["wkv", "wgate"] {
            checkpoint.expect(
                &format!("{prefix}.{projection}.weight"),
                &["BF16", "F32"],
                &[coff * head_dim, args.dim],
            )?;
        }
        checkpoint.expect(
            &format!("{prefix}.norm.weight"),
            &["BF16", "F32"],
            &[head_dim],
        )?;
        Ok(())
    };
    let base = format!("layers.{layer}.attn");
    compressor(&format!("{base}.compressor"), args.head_dim)?;
    if ratio == 4 {
        let indexer = format!("{base}.indexer");
        let wq_b_out = args.index_n_heads * args.index_head_dim;
        checkpoint.expect(
            &format!("{indexer}.wq_b.weight"),
            &["F8_E4M3"],
            &[wq_b_out, args.q_lora_rank],
        )?;
        checkpoint.expect(
            &format!("{indexer}.wq_b.scale"),
            &["F8_E8M0"],
            &[wq_b_out.div_ceil(128), args.q_lora_rank.div_ceil(128)],
        )?;
        checkpoint.expect(
            &format!("{indexer}.weights_proj.weight"),
            &["BF16", "F32"],
            &[args.index_n_heads, args.dim],
        )?;
        compressor(&format!("{indexer}.compressor"), args.index_head_dim)?;
    }
    Ok(())
}

pub(crate) struct Run<'a> {
    pub(crate) checkpoint: &'a Checkpoint,
    pub(crate) args: &'a ModelArgs,
    pub(crate) mode: NumericsMode,
    pub(crate) token: u32,
    pub(crate) pins: &'a BTreeMap<usize, Vec<usize>>,
    pub(crate) hc: HcParams,
}

fn attention_pos0(
    run: &Run<'_>,
    layer: usize,
    x: &[f32],
    stages: &mut Vec<Stage>,
) -> Result<Vec<f32>, OracleError> {
    let (ck, args, mode) = (run.checkpoint, run.args, run.mode);
    let prefix = format!("layers.{layer}.attn");
    let heads = args.n_heads;
    let head_dim = args.head_dim;
    let rope_dim = args.rope_head_dim;
    let nope_dim = head_dim - rope_dim;
    let ratio = args.compress_ratios[layer];
    check_compression_geometry(ck, args, layer, ratio)?;

    let sink = read_floats(ck, &format!("{prefix}.attn_sink"), &[heads])?;
    let wq_a = load_fp8(ck, &format!("{prefix}.wq_a"), args.q_lora_rank, args.dim)?;
    let q_norm = read_floats(ck, &format!("{prefix}.q_norm.weight"), &[args.q_lora_rank])?;
    let wq_b = load_fp8(
        ck,
        &format!("{prefix}.wq_b"),
        heads * head_dim,
        args.q_lora_rank,
    )?;
    let wkv = load_fp8(ck, &format!("{prefix}.wkv"), head_dim, args.dim)?;
    let kv_norm = read_floats(ck, &format!("{prefix}.kv_norm.weight"), &[head_dim])?;
    let wo_a = load_fp8(
        ck,
        &format!("{prefix}.wo_a"),
        args.o_groups * args.o_lora_rank,
        heads * head_dim / args.o_groups,
    )?;
    let wo_b = load_fp8(
        ck,
        &format!("{prefix}.wo_b"),
        args.dim,
        args.o_groups * args.o_lora_rank,
    )?;

    // model.py:475-482: compressed layers use compress_rope_theta with YaRN,
    // pure sliding-window layers use rope_theta without YaRN.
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
    let position = 0;

    let qr = ops::rms_norm(&ops::linear(x, &wq_a, mode)?, &q_norm, args.norm_eps, mode);
    let mut q = ops::linear(&qr, &wq_b, mode)?;
    for head in q.chunks_mut(head_dim) {
        ops::head_rms_inplace(head, args.norm_eps, mode);
        ops::apply_rope(&mut head[nope_dim..], &inv_freqs, position, false, mode);
    }
    stages.push(Stage::tensor(
        format!("layer_{layer}_attn_q"),
        vec![heads, head_dim],
        q.clone(),
    ));

    let mut kv = ops::rms_norm(&ops::linear(x, &wkv, mode)?, &kv_norm, args.norm_eps, mode);
    ops::apply_rope(&mut kv[nope_dim..], &inv_freqs, position, false, mode);
    if mode == NumericsMode::UpstreamQat {
        formats::fake_quant_fp8(&mut kv[..nope_dim], 64);
    }
    stages.push(Stage::tensor(
        format!("layer_{layer}_attn_kv"),
        vec![head_dim],
        kv.clone(),
    ));

    // Key set (model.py:507-533): at position 0 with one token the Compressor
    // returns None and the Indexer / compress top-k have zero columns, so the
    // only key is the window entry.
    let plan = ops::key_plan(args.window_size, ratio, 1, args.index_topk);
    if plan.window_keys + plan.compressed_keys != 1 {
        return Err(OracleError::UnexpectedKeyCount {
            layer,
            keys: plan.window_keys + plan.compressed_keys,
        });
    }

    let scale = (head_dim as f64).powf(-0.5) as f32;
    let mut o = Vec::with_capacity(heads * head_dim);
    for (head, q_head) in q.chunks(head_dim).enumerate() {
        let mut o_head = ops::sink_attention_head(q_head, &[&kv], sink[head], scale, mode);
        // apply_rotary_emb(o[..., -rd:], freqs_cis, inverse=True) (model.py:534)
        ops::apply_rope(&mut o_head[nope_dim..], &inv_freqs, position, true, mode);
        o.extend(o_head);
    }

    let latent = ops::grouped_wo_a(&o, &wo_a, args.o_groups, args.o_lora_rank, mode)?;
    ops::linear(&latent, &wo_b, mode)
}

fn expert_forward(
    x: &[f32],
    w1: &Weight,
    w3: &Weight,
    w2: &Weight,
    limit: f32,
    route_weight: Option<f32>,
    mode: NumericsMode,
) -> Result<Vec<f32>, OracleError> {
    let gate = ops::linear(x, w1, mode)?;
    let up = ops::linear(x, w3, mode)?;
    let hidden: Vec<f32> = gate
        .iter()
        .zip(up.iter())
        .map(|(g, u)| {
            let activated = ops::swiglu(*g, *u, limit);
            let weighted = match route_weight {
                Some(weight) => weight * activated,
                None => activated,
            };
            ops::bf(mode, weighted)
        })
        .collect();
    ops::linear(&hidden, w2, mode)
}

pub(crate) fn moe_pos0(
    run: &Run<'_>,
    layer: usize,
    x: &[f32],
    stages: &mut Vec<Stage>,
) -> Result<Vec<f32>, OracleError> {
    let (ck, args, mode) = (run.checkpoint, run.args, run.mode);
    let prefix = format!("layers.{layer}.ffn");
    let inter = args.moe_inter_dim;
    let gate_weight = read_floats(
        ck,
        &format!("{prefix}.gate.weight"),
        &[args.n_routed_experts, args.dim],
    )?;
    let logits = ops::matvec_dense(x, &gate_weight, args.n_routed_experts, args.dim)?;

    let hash_layer = layer < args.n_hash_layers;
    let mut bias = None;
    let mut forced: Option<Vec<usize>> = None;
    if hash_layer {
        let name = format!("{prefix}.gate.tid2eid");
        let info = ck.expect(
            &name,
            &["I64", "I32"],
            &[args.vocab_size, args.n_activated_experts],
        )?;
        let width = if info.dtype == "I64" { 8 } else { 4 };
        let row_bytes = args.n_activated_experts * width;
        let bytes = ck.read(&name, u64::from(run.token) * row_bytes as u64, row_bytes)?;
        let mut ids = Vec::with_capacity(args.n_activated_experts);
        for chunk in bytes.chunks_exact(width) {
            let raw = if width == 8 {
                i64::from_le_bytes([
                    chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
                ])
            } else {
                i64::from(i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            };
            match usize::try_from(raw) {
                Ok(id) => ids.push(id),
                Err(_) => {
                    return Err(OracleError::InvalidRouting {
                        reason: "tid2eid holds a negative expert id",
                    });
                }
            }
        }
        forced = Some(ids);
    } else {
        bias = Some(read_floats(
            ck,
            &format!("{prefix}.gate.bias"),
            &[args.n_routed_experts],
        )?);
    }
    if let Some(pinned) = run.pins.get(&layer) {
        forced = Some(pinned.clone());
    }
    let params = GateParams {
        topk: args.n_activated_experts,
        score_func: args.score_func,
        route_scale: args.route_scale,
    };
    let routed = ops::route(&logits, bias.as_deref(), forced.as_deref(), &params)?;
    stages.push(Stage {
        name: format!("layer_{layer}_routing"),
        value: StageValue::Routing {
            ids: routed.ids.clone(),
            scores: routed.scores.clone(),
            weights: routed.weights.clone(),
        },
    });

    // The reference loops experts in ascending id order and accumulates into
    // an f32 `y` (model.py:635-640).
    let mut selected: Vec<(usize, f32)> = routed
        .ids
        .iter()
        .copied()
        .zip(routed.weights.iter().copied())
        .collect();
    selected.sort_by_key(|(id, _)| *id);
    let mut y = vec![0.0_f32; args.dim];
    for (id, weight) in selected {
        let expert = format!("{prefix}.experts.{id}");
        let w1 = load_fp4(ck, &format!("{expert}.w1"), inter, args.dim)?;
        let w3 = load_fp4(ck, &format!("{expert}.w3"), inter, args.dim)?;
        let w2 = load_fp4(ck, &format!("{expert}.w2"), args.dim, inter)?;
        let out = expert_forward(x, &w1, &w3, &w2, args.swiglu_limit, Some(weight), mode)?;
        for (slot, value) in y.iter_mut().zip(out.iter()) {
            *slot += value;
        }
    }

    let shared = format!("{prefix}.shared_experts");
    let w1 = load_fp8(ck, &format!("{shared}.w1"), inter, args.dim)?;
    let w3 = load_fp8(ck, &format!("{shared}.w3"), inter, args.dim)?;
    let w2 = load_fp8(ck, &format!("{shared}.w2"), args.dim, inter)?;
    let shared_out = expert_forward(x, &w1, &w3, &w2, args.swiglu_limit, None, mode)?;
    stages.push(Stage::tensor(
        format!("layer_{layer}_shared"),
        vec![args.dim],
        shared_out.clone(),
    ));
    for (slot, value) in y.iter_mut().zip(shared_out.iter()) {
        *slot += value;
    }
    for slot in y.iter_mut() {
        *slot = ops::bf(mode, *slot);
    }
    stages.push(Stage::tensor(
        format!("layer_{layer}_ffn_out"),
        vec![args.dim],
        y.clone(),
    ));
    Ok(y)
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

pub fn layer0_attn_norm_input(
    checkpoint: &Checkpoint,
    args: &ModelArgs,
    token: u32,
    mode: NumericsMode,
) -> Result<Vec<f32>, OracleError> {
    args.validate()?;
    if token as usize >= args.vocab_size {
        return Err(OracleError::InvalidToken {
            token,
            vocab_size: args.vocab_size,
        });
    }
    let dim = args.dim;
    checkpoint.expect("embed.weight", &["BF16"], &[args.vocab_size, dim])?;
    let row_bytes = dim * 2;
    let bytes = checkpoint.read(
        "embed.weight",
        u64::from(token) * row_bytes as u64,
        row_bytes,
    )?;
    let embedding = decode_float_tensor("BF16", &bytes);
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
    let hc_fn = read_floats(
        checkpoint,
        "layers.0.hc_attn_fn",
        &[args.mix_hc(), args.hc_mult * dim],
    )?;
    let hc_base = read_floats(checkpoint, "layers.0.hc_attn_base", &[args.mix_hc()])?;
    let hc_scale = read_floats(checkpoint, "layers.0.hc_attn_scale", &[3])?;
    let norm = read_floats(checkpoint, "layers.0.attn_norm.weight", &[dim])?;
    let (mixed, _) = ops::hc_pre(&streams, &hc_fn, &hc_scale, &hc_base, &hc, mode)?;
    Ok(ops::rms_norm(&mixed, &norm, args.norm_eps, mode))
}

#[allow(
    dead_code,
    reason = "used only by the ignored real hyper-connection target"
)]
fn embedded_streams(
    checkpoint: &Checkpoint,
    args: &ModelArgs,
    token: u32,
) -> Result<Vec<f32>, OracleError> {
    args.validate()?;
    if token as usize >= args.vocab_size {
        return Err(OracleError::InvalidToken {
            token,
            vocab_size: args.vocab_size,
        });
    }
    let dim = args.dim;
    checkpoint.expect("embed.weight", &["BF16"], &[args.vocab_size, dim])?;
    let row_bytes = dim * 2;
    let bytes = checkpoint.read(
        "embed.weight",
        u64::from(token) * row_bytes as u64,
        row_bytes,
    )?;
    let embedding = decode_float_tensor("BF16", &bytes);
    let mut streams = Vec::with_capacity(args.hc_mult * dim);
    for _ in 0..args.hc_mult {
        streams.extend_from_slice(&embedding);
    }
    Ok(streams)
}

#[allow(
    dead_code,
    reason = "used only by the ignored real hyper-connection target"
)]
#[derive(Debug, Clone)]
pub struct Layer0AttentionSite {
    pub streams: Vec<f32>,
    pub hc_pre: Vec<f32>,
    pub pre: Vec<f32>,
    pub post: Vec<f32>,
    pub comb: Vec<f32>,
    pub attn_norm: Vec<f32>,
    pub attn_out: Vec<f32>,
    pub hc_post: Vec<f32>,
}

#[allow(
    dead_code,
    reason = "used only by the ignored real hyper-connection target"
)]
pub fn layer0_attention_site(
    checkpoint: &Checkpoint,
    args: &ModelArgs,
    token: u32,
    mode: NumericsMode,
) -> Result<Layer0AttentionSite, OracleError> {
    let streams = embedded_streams(checkpoint, args, token)?;
    let dim = args.dim;
    let hc = HcParams {
        hc: args.hc_mult,
        dim,
        sinkhorn_iters: args.hc_sinkhorn_iters,
        norm_eps: args.norm_eps,
        eps: args.hc_eps,
    };
    let pins = BTreeMap::new();
    let run = Run {
        checkpoint,
        args,
        mode,
        token,
        pins: &pins,
        hc,
    };
    let hc_fn = read_floats(
        checkpoint,
        "layers.0.hc_attn_fn",
        &[args.mix_hc(), args.hc_mult * dim],
    )?;
    let hc_base = read_floats(checkpoint, "layers.0.hc_attn_base", &[args.mix_hc()])?;
    let hc_scale = read_floats(checkpoint, "layers.0.hc_attn_scale", &[3])?;
    let norm = read_floats(checkpoint, "layers.0.attn_norm.weight", &[dim])?;
    let (mixed, coeffs) = ops::hc_pre(&streams, &hc_fn, &hc_scale, &hc_base, &hc, mode)?;
    let attn_norm = ops::rms_norm(&mixed, &norm, args.norm_eps, mode);
    let mut stages = Vec::new();
    let attn_out = attention_pos0(&run, 0, &attn_norm, &mut stages)?;
    let post_streams = ops::hc_post(
        &attn_out,
        &streams,
        &coeffs.post,
        &coeffs.comb,
        args.hc_mult,
        mode,
    );
    Ok(Layer0AttentionSite {
        streams,
        hc_pre: mixed,
        pre: coeffs.pre,
        post: coeffs.post,
        comb: coeffs.comb,
        attn_norm,
        attn_out,
        hc_post: post_streams,
    })
}

#[allow(
    dead_code,
    reason = "used only by the ignored real hyper-connection target"
)]
pub fn head_collapse_of_embedding(
    checkpoint: &Checkpoint,
    args: &ModelArgs,
    token: u32,
    mode: NumericsMode,
) -> Result<(Vec<f32>, Vec<f32>), OracleError> {
    let streams = embedded_streams(checkpoint, args, token)?;
    let dim = args.dim;
    let hc = HcParams {
        hc: args.hc_mult,
        dim,
        sinkhorn_iters: args.hc_sinkhorn_iters,
        norm_eps: args.norm_eps,
        eps: args.hc_eps,
    };
    let head_fn = read_floats(
        checkpoint,
        "hc_head_fn",
        &[args.hc_mult, args.hc_mult * dim],
    )?;
    let head_base = read_floats(checkpoint, "hc_head_base", &[args.hc_mult])?;
    let head_scale = read_floats(checkpoint, "hc_head_scale", &[1])?;
    let collapsed = ops::hc_head(&streams, &head_fn, &head_scale, &head_base, &hc, mode)?;
    Ok((streams, collapsed))
}

#[allow(
    dead_code,
    reason = "used only by the runtime latent-attention targets"
)]
#[derive(Debug, Clone)]
pub struct AttentionStages {
    pub q: Vec<f32>,
    pub kv: Vec<f32>,
    pub attn_out: Vec<f32>,
}

#[allow(
    dead_code,
    reason = "used only by the runtime latent-attention targets"
)]
pub fn attention_stages(
    checkpoint: &Checkpoint,
    args: &ModelArgs,
    layer: usize,
    x: &[f32],
    mode: NumericsMode,
) -> Result<AttentionStages, OracleError> {
    let hc = HcParams {
        hc: args.hc_mult,
        dim: args.dim,
        sinkhorn_iters: args.hc_sinkhorn_iters,
        norm_eps: args.norm_eps,
        eps: args.hc_eps,
    };
    let pins = BTreeMap::new();
    let run = Run {
        checkpoint,
        args,
        mode,
        token: 0,
        pins: &pins,
        hc,
    };
    let mut stages = Vec::new();
    let attn_out = attention_pos0(&run, layer, x, &mut stages)?;
    let take = |suffix: &str| -> Result<Vec<f32>, OracleError> {
        let name = format!("layer_{layer}_attn_{suffix}");
        for stage in &stages {
            if stage.name == name
                && let StageValue::Tensor { values, .. } = &stage.value
            {
                return Ok(values.clone());
            }
        }
        Err(OracleError::InvalidShape {
            what: "attention stage is missing",
        })
    };
    Ok(AttentionStages {
        q: take("q")?,
        kv: take("kv")?,
        attn_out,
    })
}

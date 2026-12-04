use std::collections::BTreeMap;

use crate::config::{ModelArgs, NumericsMode};
use crate::error::OracleError;
use crate::formats;
use crate::ops::{self, HcParams};
use crate::safetensors::Checkpoint;
use crate::summary::{Stage, StageValue};

use super::{Run, check_compression_geometry, load_fp8, read_floats};

pub(super) fn attention_pos0(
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

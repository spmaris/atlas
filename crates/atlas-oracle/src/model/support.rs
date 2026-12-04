use std::collections::BTreeMap;

use crate::config::{ModelArgs, NumericsMode};
use crate::error::OracleError;
use crate::ops::{self, HcParams};
use crate::safetensors::Checkpoint;

use super::{Run, attention_pos0, decode_float_tensor, read_floats};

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

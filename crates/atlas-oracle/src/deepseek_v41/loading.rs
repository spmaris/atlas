//! Reads the checkpoint into the module structs. Every shape and type is
//! checked here, so evaluation needs no shape errors. Table rows and routed
//! experts are read when they are used.
use crate::config::NumericsMode;
use crate::error::OracleError;
use crate::formats::{bf16_to_f32, e4m3_decode, ue8m0_decode};
use crate::safetensors::Checkpoint;

use super::attention::Attention;
use super::compressor::Compressor;
use super::config::{DeepSeekV41Config, EngramConfig, QUANT_BLOCK};
use super::engram::Engram;
use super::hyper_connection::HyperConnection;
use super::indexer::{Indexer, KeyProjection};
use super::math::{Rotary, YarnParams, stored};
use super::matrix::{DenseMatrix, QuantFormat, QuantMatrix};
use super::moe::{Expert, Router};
use super::roles::{LayerRole, SelectionRole};

/// A BF16 or F32 tensor as f32 values.
pub fn read_floats(
    checkpoint: &Checkpoint,
    name: &str,
    shape: &[usize],
) -> Result<Vec<f32>, OracleError> {
    let is_bf16 = match checkpoint.expect(name, &["BF16", "F32"], shape) {
        Ok(info) => info.dtype == "BF16",
        Err(error) => return Err(error),
    };
    let bytes = match checkpoint.read_all(name) {
        Ok(bytes) => bytes,
        Err(error) => return Err(error),
    };
    Ok(if is_bf16 {
        let (pairs, _) = bytes.as_chunks::<2>();
        pairs
            .iter()
            .map(|pair| bf16_to_f32(u16::from_le_bytes(*pair)))
            .collect()
    } else {
        let (words, _) = bytes.as_chunks::<4>();
        words.iter().map(|word| f32::from_le_bytes(*word)).collect()
    })
}

/// `N` float tensors named `prefix` plus suffix.
fn float_tensors<const N: usize>(
    checkpoint: &Checkpoint,
    prefix: &str,
    specs: [(&str, &[usize]); N],
) -> Result<[Vec<f32>; N], OracleError> {
    let mut tensors = [const { Vec::new() }; N];
    for (slot, (suffix, shape)) in tensors.iter_mut().zip(specs) {
        *slot = match read_floats(checkpoint, &format!("{prefix}{suffix}"), shape) {
            Ok(values) => values,
            Err(error) => return Err(error),
        };
    }
    Ok(tensors)
}

fn quant_matrix(
    checkpoint: &Checkpoint,
    name: &str,
    format: QuantFormat,
    out: usize,
    inp: usize,
) -> Result<QuantMatrix, OracleError> {
    let code_type = match format {
        QuantFormat::Fp8 => "F8_E4M3",
        QuantFormat::Fp4 => "I8",
    };
    let parts = [
        (
            format!("{name}.weight"),
            code_type,
            QuantMatrix::code_shape(format, out, inp),
        ),
        (
            format!("{name}.scale"),
            "F8_E8M0",
            QuantMatrix::scale_shape(format, out, inp),
        ),
    ];
    let mut loaded = [const { Vec::new() }; 2];
    for (slot, (name, dtype, shape)) in loaded.iter_mut().zip(parts) {
        match checkpoint.expect(&name, &[dtype], &shape) {
            Ok(_) => {}
            Err(error) => return Err(error),
        }
        *slot = match checkpoint.read_all(&name) {
            Ok(bytes) => bytes,
            Err(error) => return Err(error),
        };
    }
    let [codes, scales] = loaded;
    Ok(QuantMatrix {
        format,
        out,
        inp,
        codes,
        scales,
    })
}

/// `N` quantised matrices of one format: name suffix, rows, columns.
fn quant_matrices<const N: usize>(
    checkpoint: &Checkpoint,
    prefix: &str,
    format: QuantFormat,
    specs: [(&str, usize, usize); N],
) -> Result<[QuantMatrix; N], OracleError> {
    let mut failure = None;
    let matrices = specs.map(|(suffix, out, inp)| {
        let empty = QuantMatrix {
            format,
            out,
            inp,
            codes: Vec::new(),
            scales: Vec::new(),
        };
        if failure.is_some() {
            return empty;
        }
        match quant_matrix(checkpoint, &format!("{prefix}{suffix}"), format, out, inp) {
            Ok(matrix) => matrix,
            Err(error) => {
                failure = Some(error);
                empty
            }
        }
    });
    match failure {
        Some(error) => Err(error),
        None => Ok(matrices),
    }
}

fn dense(inp: usize, values: Vec<f32>) -> DenseMatrix {
    DenseMatrix { inp, values }
}

pub fn load_expert(
    checkpoint: &Checkpoint,
    config: &DeepSeekV41Config,
    prefix: &str,
    format: QuantFormat,
) -> Result<Expert, OracleError> {
    let (dim, inner) = (config.dim, config.moe_inter_dim);
    let specs = [("w1", inner, dim), ("w2", dim, inner), ("w3", inner, dim)];
    match quant_matrices(checkpoint, prefix, format, specs) {
        Ok([w1, w2, w3]) => Ok(Expert {
            w1,
            w2,
            w3,
            limit: config.swiglu_limit,
        }),
        Err(error) => Err(error),
    }
}

pub fn load_router(
    checkpoint: &Checkpoint,
    config: &DeepSeekV41Config,
    layer: usize,
) -> Result<Router, OracleError> {
    let experts = config.n_routed_experts;
    let specs: [(&str, &[usize]); 2] = [("weight", &[experts, config.dim]), ("bias", &[experts])];
    match float_tensors(checkpoint, &format!("layers.{layer}.ffn.gate."), specs) {
        Ok([weight, bias]) => Ok(Router {
            weight: dense(config.dim, weight),
            bias,
            active: config.n_activated_experts,
            route_scale: config.route_scale,
        }),
        Err(error) => Err(error),
    }
}

/// `part` is `attn` or `ffn`.
pub fn load_hyper_connection(
    checkpoint: &Checkpoint,
    config: &DeepSeekV41Config,
    layer: usize,
    part: &str,
) -> Result<HyperConnection, OracleError> {
    let state_width = config.hc_mult * config.dim;
    let specs: [(&str, &[usize]); 3] = [
        ("fn", &[config.mix_width(), state_width]),
        ("base", &[config.mix_width()]),
        ("scale", &[3]),
    ];
    match float_tensors(checkpoint, &format!("layers.{layer}.hc_{part}_"), specs) {
        Ok([projection, base, scale]) => Ok(HyperConnection {
            projection: dense(state_width, projection),
            base,
            scale,
            streams: config.hc_mult,
            sinkhorn_iters: config.hc_sinkhorn_iters,
            norm_eps: config.norm_eps,
            eps: config.hc_eps,
        }),
        Err(error) => Err(error),
    }
}

pub fn load_engram(
    checkpoint: &Checkpoint,
    config: &DeepSeekV41Config,
    engram: &EngramConfig,
    layer: usize,
) -> Result<Engram, OracleError> {
    let prefix = format!("layers.{layer}.engram.");
    let out = config.dim * (config.hc_mult + 1);
    let inp = engram.rows_per_token() * engram.head_dim;
    let wkv = match quant_matrix(
        checkpoint,
        &format!("{prefix}wkv"),
        QuantFormat::Fp8,
        out,
        inp,
    ) {
        Ok(wkv) => wkv,
        Err(error) => return Err(error),
    };
    let shape = [config.hc_mult, config.dim];
    let specs: [(&str, &[usize]); 2] = [("q_weight", &shape), ("k_weight", &shape)];
    match float_tensors(checkpoint, &prefix, specs) {
        Ok([q_weight, k_weight]) => Ok(Engram {
            wkv,
            q_weight,
            k_weight,
            dim: config.dim,
            norm_eps: config.norm_eps,
        }),
        Err(error) => Err(error),
    }
}

/// `ParallelEngramEmbedding.forward`: the table rows as numbers, one after
/// another. `table` counts Engram layers.
pub fn read_engram_rows(
    checkpoint: &Checkpoint,
    engram: &EngramConfig,
    table: usize,
    rows: &[u64],
) -> Result<Vec<f32>, OracleError> {
    let prefix = format!("layers.{}.engram.embed", engram.layer_ids[table]);
    let scales_per_row = engram.head_dim / QUANT_BLOCK;
    let parts = [
        (format!("{prefix}.weight"), "F8_E4M3", engram.head_dim),
        (format!("{prefix}.scale"), "F8_E8M0", scales_per_row),
    ];
    let mut loaded = [const { Vec::new() }; 2];
    for (slot, (name, dtype, width)) in loaded.iter_mut().zip(parts) {
        match checkpoint.expect(&name, &[dtype], &[engram.num_embeddings[table], width]) {
            Ok(_) => {}
            Err(error) => return Err(error),
        }
        for row in rows {
            match checkpoint.read(&name, row * width as u64, width) {
                Ok(bytes) => slot.extend(bytes),
                Err(error) => return Err(error),
            }
        }
    }
    let [codes, scales] = loaded;
    Ok(codes
        .chunks(QUANT_BLOCK)
        .zip(&scales)
        .flat_map(|(codes, scale)| {
            let scale = ue8m0_decode(*scale);
            codes.iter().map(move |code| e4m3_decode(*code) * scale)
        })
        .collect())
}

fn load_compressor(
    checkpoint: &Checkpoint,
    config: &DeepSeekV41Config,
    prefix: &str,
    ratio: usize,
) -> Result<Compressor, OracleError> {
    let prefix = format!("{prefix}compressor.");
    let shape = [config.head_dim, config.dim];
    let specs: [(&str, &[usize]); 2] =
        [("wkv.weight", &shape), ("norm.weight", &[config.head_dim])];
    let [wkv, norm] = match float_tensors(checkpoint, &prefix, specs) {
        Ok(tensors) => tensors,
        Err(error) => return Err(error),
    };
    let wgate = if ratio > 1 {
        match read_floats(checkpoint, &format!("{prefix}wgate.weight"), &shape) {
            Ok(values) => Some(dense(config.dim, values)),
            Err(error) => return Err(error),
        }
    } else {
        None
    };
    Ok(Compressor {
        ratio,
        wkv: dense(config.dim, wkv),
        wgate,
        norm,
        norm_eps: config.norm_eps,
    })
}

fn load_indexer(
    checkpoint: &Checkpoint,
    config: &DeepSeekV41Config,
    prefix: &str,
    owns_keys: bool,
    role: super::roles::CandidateRole,
) -> Result<Indexer, OracleError> {
    let prefix = format!("{prefix}indexer.");
    let width = config.index_head_dim;
    let wq_b = match quant_matrix(
        checkpoint,
        &format!("{prefix}wq_b"),
        QuantFormat::Fp8,
        config.index_n_heads * width,
        config.q_lora_rank,
    ) {
        Ok(wq_b) => wq_b,
        Err(error) => return Err(error),
    };
    let weights_proj = match read_floats(
        checkpoint,
        &format!("{prefix}weights_proj.weight"),
        &[config.index_n_heads, config.dim],
    ) {
        Ok(values) => dense(config.dim, values),
        Err(error) => return Err(error),
    };
    let key = if owns_keys {
        let specs: [(&str, &[usize]); 2] = [
            ("wk.weight", &[width, config.head_dim]),
            ("k_norm.weight", &[width]),
        ];
        match float_tensors(checkpoint, &prefix, specs) {
            Ok([wk, norm]) => Some(KeyProjection {
                wk: dense(config.head_dim, wk),
                norm,
                norm_eps: config.norm_eps,
            }),
            Err(error) => return Err(error),
        }
    } else {
        None
    };
    Ok(Indexer {
        wq_b,
        weights_proj,
        key,
        n_heads: config.index_n_heads,
        head_dim: width,
        topk: config.index_topk,
        role,
        candidates: config.candidates,
    })
}

pub fn load_attention(
    checkpoint: &Checkpoint,
    config: &DeepSeekV41Config,
    layer: usize,
    role: LayerRole,
    mode: NumericsMode,
) -> Result<Attention, OracleError> {
    let prefix = format!("layers.{layer}.attn.");
    let (heads, head_dim, rank) = (config.n_heads, config.head_dim, config.q_lora_rank);
    let o_rank = config.o_groups * config.o_lora_rank;
    let quantised = [
        ("wq_a", rank, config.dim),
        ("wq_b", heads * head_dim, rank),
        ("wkv", head_dim, config.dim),
        ("wo_a", o_rank, heads * head_dim / config.o_groups),
        ("wo_b", config.dim, o_rank),
    ];
    let [wq_a, wq_b, wkv, wo_a, wo_b] =
        match quant_matrices(checkpoint, &prefix, QuantFormat::Fp8, quantised) {
            Ok(matrices) => matrices,
            Err(error) => return Err(error),
        };
    let floats: [(&str, &[usize]); 3] = [
        ("attn_sink", &[heads]),
        ("q_norm.weight", &[rank]),
        ("kv_norm.weight", &[head_dim]),
    ];
    let [sink, q_norm, kv_norm] = match float_tensors(checkpoint, &prefix, floats) {
        Ok(tensors) => tensors,
        Err(error) => return Err(error),
    };
    let (mut compressor, mut indexer) = (None, None);
    let mut rotary = Rotary::new(config.rope_head_dim, config.rope_theta, None);
    if let LayerRole::Compressed {
        ratio,
        kv_source,
        selection,
    } = role
    {
        // Compressed layers rotate with their own base, and YaRN when the
        // trained length is set (model.py:681-697).
        let yarn = (config.original_seq_len > 0).then_some(YarnParams {
            original_seq_len: config.original_seq_len,
            factor: config.rope_factor,
            beta_fast: config.beta_fast,
            beta_slow: config.beta_slow,
        });
        rotary = Rotary::new(config.rope_head_dim, config.compress_rope_theta, yarn);
        if kv_source == layer {
            compressor = match load_compressor(checkpoint, config, &prefix, ratio) {
                Ok(compressor) => Some(compressor),
                Err(error) => return Err(error),
            };
        }
        if let SelectionRole::Own(candidate_role) = selection {
            let owns_keys = kv_source == layer;
            indexer = match load_indexer(checkpoint, config, &prefix, owns_keys, candidate_role) {
                Ok(indexer) => Some(indexer),
                Err(error) => return Err(error),
            };
        }
    }
    // `convert.py` turns wo_a into BF16 numbers.
    let wo_a_values = (0..wo_a.out)
        .flat_map(|row| wo_a.row_values(row))
        .map(|value| stored(mode, value))
        .collect();
    Ok(Attention {
        role,
        head_dim,
        window: config.window_size,
        groups: config.o_groups,
        norm_eps: config.norm_eps,
        sink,
        wq_a,
        q_norm,
        wq_b,
        wkv,
        kv_norm,
        wo_a: dense(wo_a.inp, wo_a_values),
        wo_b,
        rotary,
        compressor,
        indexer,
    })
}

//! Checkpoint loading. Dense weights stay bf16 bits (`Mat`) and are read once;
//! routed experts, embedding rows and PLE table rows are read per use as byte
//! sub-ranges of their tensors so no shard is ever read whole.
use super::attention::AttentionWeights;
use super::config::{IndexerConfig, LayerKind, Qwen4Config};
use super::gated_delta_net::GdnWeights;
use super::hyper_connection::HyperWeights;
use super::indexer::IndexerWeights;
use super::math::Mat;
use super::moe::{ExpertMat, ExpertWeights, MoeWeights, expert_byte_range};
use super::ple::PleWeights;
use super::ple_hash::PleHash;
use crate::error::OracleError;
use crate::formats::bf16_to_f32;
use crate::safetensors::Checkpoint;

pub const PREFIX: &str = "model.language_model.";
/// Largest single read while loading a dense matrix.
const CHUNK_BYTES: usize = 64 << 20;

pub enum Mixer {
    Gdn(GdnWeights),
    Attention(AttentionWeights, IndexerWeights),
}

pub struct LayerWeights {
    pub attn_hc: HyperWeights,
    pub mlp_hc: HyperWeights,
    pub mixer: Mixer,
    pub moe: MoeWeights,
    pub ple: Option<PleWeights>,
}

pub struct Weights {
    pub layers: Vec<LayerWeights>,
    pub final_mixer: HyperWeights,
    pub lm_head: Mat,
}

pub fn decode_bf16(bytes: &[u8]) -> Vec<u16> {
    let (pairs, _) = bytes.as_chunks::<2>();
    pairs.iter().map(|b| u16::from_le_bytes(*b)).collect()
}

/// A dense matrix: the int8 form when `{base}.qweight` is an I8 tensor in the
/// index (`name` is `{base}.weight`), else the bf16 `name` tensor.
pub fn load_mat(ck: &Checkpoint, name: &str, rows: usize, cols: usize) -> Result<Mat, OracleError> {
    if let Some(base) = name.strip_suffix(".weight") {
        let qweight = format!("{base}.qweight");
        let is_int8 = match ck.info(&qweight) {
            Ok(info) => info.dtype == "I8",
            Err(_) => false,
        };
        if is_int8 {
            return load_int8_mat(ck, base, rows, cols);
        }
    }
    ck.expect(name, &["BF16"], &[rows, cols])?;
    let total = rows * cols * 2;
    let mut data = Vec::with_capacity(rows * cols);
    let mut offset = 0;
    while offset < total {
        let len = CHUNK_BYTES.min(total - offset);
        data.extend(decode_bf16(&ck.read(name, offset as u64, len)?));
        offset += len;
    }
    Ok(Mat::new(rows, cols, data))
}

fn load_int8_mat(
    ck: &Checkpoint,
    base: &str,
    rows: usize,
    cols: usize,
) -> Result<Mat, OracleError> {
    let qweight = format!("{base}.qweight");
    let scales = format!("{base}.scales");
    ck.expect(&qweight, &["I8"], &[rows, cols])?;
    ck.expect(&scales, &["F32"], &[rows])?;
    let total = rows * cols;
    let mut codes: Vec<i8> = Vec::with_capacity(total);
    let mut offset = 0;
    while offset < total {
        let len = CHUNK_BYTES.min(total - offset);
        codes.extend(
            ck.read(&qweight, offset as u64, len)?
                .iter()
                .map(|b| *b as i8),
        );
        offset += len;
    }
    let bytes = ck.read_all(&scales)?;
    let (quads, _) = bytes.as_chunks::<4>();
    let scales = quads.iter().map(|b| f32::from_le_bytes(*b)).collect();
    Ok(Mat::new_int8(rows, cols, codes, scales))
}

/// A whole small tensor as f32 (BF16 or F32 on disk).
pub fn load_vec(ck: &Checkpoint, name: &str, shape: &[usize]) -> Result<Vec<f32>, OracleError> {
    let info = ck.expect(name, &["BF16", "F32"], shape)?;
    let is_bf16 = info.dtype == "BF16";
    let bytes = ck.read_all(name)?;
    Ok(if is_bf16 {
        decode_bf16(&bytes).into_iter().map(bf16_to_f32).collect()
    } else {
        let (quads, _) = bytes.as_chunks::<4>();
        quads.iter().map(|b| f32::from_le_bytes(*b)).collect()
    })
}

fn load_i64s(ck: &Checkpoint, name: &str, len: usize) -> Result<Vec<i64>, OracleError> {
    ck.expect(name, &["I64"], &[len])?;
    let bytes = ck.read_all(name)?;
    let (words, _) = bytes.as_chunks::<8>();
    Ok(words.iter().map(|b| i64::from_le_bytes(*b)).collect())
}

/// Rows `[row0, row0 + rows)` of a `[_, cols]` bf16 tensor as f32.
pub fn read_rows(
    ck: &Checkpoint,
    name: &str,
    row0: usize,
    rows: usize,
    cols: usize,
) -> Result<Vec<f32>, OracleError> {
    let total_rows = ck.info(name)?.shape[0];
    ck.expect(name, &["BF16"], &[total_rows, cols])?;
    if row0 + rows > total_rows {
        return Err(OracleError::TensorOutOfBounds {
            name: name.to_owned(),
        });
    }
    let bytes = ck.read(name, (row0 * cols * 2) as u64, rows * cols * 2)?;
    Ok(decode_bf16(&bytes).into_iter().map(bf16_to_f32).collect())
}

/// Expert `e` of a layer, read as byte sub-ranges of the fused tensors.
pub fn load_expert(
    ck: &Checkpoint,
    cfg: &Qwen4Config,
    layer: usize,
    e: usize,
) -> Result<ExpertWeights, OracleError> {
    let base = format!("{PREFIX}layers.{layer}.mlp.experts.");
    let (hidden, inter) = (cfg.hidden, cfg.moe_inter);
    let gate_up = format!("{base}gate_up_proj");
    let down = format!("{base}down_proj");
    ck.expect(&gate_up, &["BF16"], &[cfg.experts, 2 * inter, hidden])?;
    ck.expect(&down, &["BF16"], &[cfg.experts, hidden, inter])?;
    let (off, len) = expert_byte_range(e, 2 * inter, hidden);
    let gu = Mat::new(
        2 * inter,
        hidden,
        decode_bf16(&ck.read(&gate_up, off, len)?),
    );
    let (off, len) = expert_byte_range(e, hidden, inter);
    let dn = Mat::new(hidden, inter, decode_bf16(&ck.read(&down, off, len)?));
    Ok(ExpertWeights {
        gate_up: ExpertMat::Bf16(gu),
        down: ExpertMat::Bf16(dn),
    })
}

fn load_hyper(
    ck: &Checkpoint,
    cfg: &Qwen4Config,
    prefix: &str,
    inject: bool,
) -> Result<HyperWeights, OracleError> {
    let width = cfg.stream_width();
    Ok(HyperWeights {
        norm: load_vec(ck, &format!("{prefix}hc_norm.weight"), &[width])?,
        down: load_mat(
            ck,
            &format!("{prefix}input_mix_weight_down.weight"),
            cfg.hc_lowrank,
            width,
        )?,
        up: load_mat(
            ck,
            &format!("{prefix}input_mix_weight_up.weight"),
            width,
            cfg.hc_lowrank,
        )?,
        inject: if inject {
            Some(load_mat(
                ck,
                &format!("{prefix}block_inject_weight.weight"),
                cfg.hc_count,
                width,
            )?)
        } else {
            None
        },
    })
}

fn load_gdn(ck: &Checkpoint, cfg: &Qwen4Config, p: &str) -> Result<GdnWeights, OracleError> {
    let (h, nv, dv) = (cfg.hidden, cfg.gdn_value_heads, cfg.gdn_value_dim);
    let conv_dim = cfg.gdn_conv_dim();
    let n = |s: &str| format!("{p}linear_attn.{s}");
    Ok(GdnWeights {
        in_proj_qkv: load_mat(ck, &n("in_proj_qkv.weight"), conv_dim, h)?,
        in_proj_z: load_mat(ck, &n("in_proj_z.weight"), nv * dv, h)?,
        in_proj_b: load_mat(ck, &n("in_proj_b.weight"), nv, h)?,
        in_proj_a: load_mat(ck, &n("in_proj_a.weight"), nv, h)?,
        conv: load_vec(ck, &n("conv1d.weight"), &[conv_dim, 1, cfg.gdn_conv_kernel])?,
        a_log: load_vec(ck, &n("A_log"), &[nv])?,
        dt_bias: load_vec(ck, &n("dt_bias"), &[nv])?,
        norm: load_vec(ck, &n("norm.weight"), &[dv])?,
        out_proj: load_mat(ck, &n("out_proj.weight"), h, nv * dv)?,
    })
}

fn load_attention(
    ck: &Checkpoint,
    cfg: &Qwen4Config,
    p: &str,
) -> Result<AttentionWeights, OracleError> {
    let (h, nh, nkv, hd) = (cfg.hidden, cfg.heads, cfg.kv_heads, cfg.head_dim);
    let n = |s: &str| format!("{p}self_attn.{s}");
    Ok(AttentionWeights {
        q_proj: load_mat(ck, &n("q_proj.weight"), nh * hd * 2, h)?,
        k_proj: load_mat(ck, &n("k_proj.weight"), nkv * hd, h)?,
        v_proj: load_mat(ck, &n("v_proj.weight"), nkv * hd, h)?,
        o_proj: load_mat(ck, &n("o_proj.weight"), h, nh * hd)?,
        q_norm: load_vec(ck, &n("q_norm.weight"), &[hd])?,
        k_norm: load_vec(ck, &n("k_norm.weight"), &[hd])?,
    })
}

fn load_indexer(
    ck: &Checkpoint,
    cfg: &Qwen4Config,
    icfg: &IndexerConfig,
    p: &str,
) -> Result<IndexerWeights, OracleError> {
    let hd = icfg.head_dim;
    let n = |s: &str| format!("{p}self_attn.indexer.{s}");
    Ok(IndexerWeights {
        qk_proj: load_mat(
            ck,
            &n("index_qk_proj.weight"),
            (icfg.heads + 1) * hd,
            cfg.hidden,
        )?,
        q_norm: load_vec(ck, &n("q_layernorm.weight"), &[hd])?,
        k_norm: load_vec(ck, &n("k_layernorm.weight"), &[hd])?,
    })
}

fn load_moe(ck: &Checkpoint, cfg: &Qwen4Config, p: &str) -> Result<MoeWeights, OracleError> {
    let (h, sf) = (cfg.hidden, cfg.shared_inter);
    let n = |s: &str| format!("{p}mlp.{s}");
    Ok(MoeWeights {
        router: load_mat(ck, &n("gate.weight"), cfg.experts, h)?,
        shared_gate: load_mat(ck, &n("shared_expert.gate_proj.weight"), sf, h)?,
        shared_up: load_mat(ck, &n("shared_expert.up_proj.weight"), sf, h)?,
        shared_down: load_mat(ck, &n("shared_expert.down_proj.weight"), h, sf)?,
        shared_expert_gate: load_mat(ck, &n("shared_expert_gate.weight"), 1, h)?,
    })
}

fn load_ple(
    ck: &Checkpoint,
    cfg: &Qwen4Config,
    p: &str,
    ple_idx: usize,
) -> Result<PleWeights, OracleError> {
    let (h, width, dim) = (cfg.hidden, cfg.stream_width(), cfg.ple_embed_dim);
    let n = |s: &str| format!("{p}ple.{s}");
    let hash = PleHash::new(cfg, ple_idx);
    let stored = |s: &str, len| load_i64s(ck, &n(&format!("ple_embedding.{s}")), len);
    let heads = cfg.ngram_heads();
    let same = stored("layer_multipliers", cfg.ngram_size)? == hash.multipliers
        && stored("ngram_heads_vocab_sizes", heads)? == hash.head_sizes
        && stored("ngram_heads_offsets", heads)? == hash.head_offsets;
    if !same {
        return Err(OracleError::InvalidConfig {
            field: "ple_embedding",
            reason: "derived hash constants differ from the stored buffers",
        });
    }
    Ok(PleWeights {
        key_proj: load_mat(ck, &n("key_proj.weight"), width, dim)?,
        value_proj: load_mat(ck, &n("value_proj.weight"), h, dim)?,
        norm_key: load_vec(ck, &n("norm_key.weight"), &[width])?,
        norm_query: load_vec(ck, &n("norm_query.weight"), &[width])?,
        norm_conv: load_vec(ck, &n("norm_conv.weight"), &[width])?,
        conv: load_vec(ck, &n("conv1d.weight"), &[width, 1, cfg.ple_conv_kernel])?,
        hash,
    })
}

/// Gathers the `ple_row_width`-wide table rows (global row ids) from the
/// 128 shard tensors; row `r` lives in shard `r / shard_rows`.
pub fn read_ple_rows(
    ck: &Checkpoint,
    cfg: &Qwen4Config,
    layer: usize,
    rows: &[usize],
) -> Result<Vec<f32>, OracleError> {
    let name = |j: usize| {
        format!("{PREFIX}layers.{layer}.ple.ple_embedding.ngram_embedding.shard_{j}.weight")
    };
    let shard_rows = ck.info(&name(0))?.shape[0];
    let width = cfg.ple_row_width();
    let mut out = Vec::with_capacity(rows.len() * width);
    for r in rows {
        let shard = r / shard_rows;
        if shard >= cfg.ngram_shards {
            return Err(OracleError::TensorOutOfBounds { name: name(shard) });
        }
        out.extend(read_rows(ck, &name(shard), r % shard_rows, 1, width)?);
    }
    Ok(out)
}

impl Weights {
    pub fn load(
        ck: &Checkpoint,
        cfg: &Qwen4Config,
        icfg: &IndexerConfig,
    ) -> Result<Self, OracleError> {
        let mut layers = Vec::new();
        for (i, kind) in cfg.layers.iter().enumerate() {
            let p = format!("{PREFIX}layers.{i}.");
            let mixer = match kind {
                LayerKind::LinearAttention => Mixer::Gdn(load_gdn(ck, cfg, &p)?),
                LayerKind::FullAttention => Mixer::Attention(
                    load_attention(ck, cfg, &p)?,
                    load_indexer(ck, cfg, icfg, &p)?,
                ),
            };
            let ple = match cfg.ple_layers.iter().position(|l| *l == i) {
                Some(idx) => Some(load_ple(ck, cfg, &p, idx)?),
                None => None,
            };
            layers.push(LayerWeights {
                attn_hc: load_hyper(ck, cfg, &format!("{p}attn_hyper_connection."), true)?,
                mlp_hc: load_hyper(ck, cfg, &format!("{p}mlp_hyper_connection."), true)?,
                mixer,
                moe: load_moe(ck, cfg, &p)?,
                ple,
            });
        }
        Ok(Self {
            layers,
            final_mixer: load_hyper(ck, cfg, &format!("{PREFIX}hyper_connection_mixer."), false)?,
            lm_head: load_mat(ck, "lm_head.weight", cfg.vocab_size, cfg.hidden)?,
        })
    }
}

//! Tensor names of a DeepSeek V4.1 GGUF file, as llama.cpp's converter writes
//! them.
//!
//! Two kinds of Engram tensors have another form than in the published
//! checkpoint:
//!
//! * `per_layer_token_embd.weight` holds the tables of all Engram layers, one
//!   after the other in layer order, as one matrix without a scale tensor. Each
//!   layer's table is a view of its rows, decoded to F32 as they are read. The
//!   matrix may come from a file of its own.
//! * `blk.N.engram_gate.weight` is the product `engram.q_weight *
//!   engram.k_weight` in F32, which is exact for the published BF16 values and
//!   is all the gate needs of them.

use std::path::Path;

use atlas_checkpoint::{Gguf, GgufLayout, GgufView};
use atlas_model_api::{GgufName, GgufNames, GgufSettingsError, GgufTensorMap, ModelError};

use crate::{DeepSeekV41Config, declare::ENGRAM_GATE};

/// `general.architecture` of DeepSeek V4.1 files.
pub const ARCHITECTURE: &str = "deepseek41";
pub(crate) const EMBEDDING: &str = "token_embd.weight";
/// The tables of all Engram layers.
pub const JOINED_TABLES: &str = "per_layer_token_embd.weight";

const GLOBAL: &[GgufName] = &[
    (EMBEDDING, "embed.weight"),
    ("output_norm.weight", "norm.weight"),
    ("output.weight", "head.weight"),
];

/// Tensors of one layer: name after `blk.N.`, name after `layers.N.`.
const LAYER: &[GgufName] = &[
    ("hc_attn_fn.weight", "hc_attn_fn"),
    ("hc_attn_base.weight", "hc_attn_base"),
    ("hc_attn_scale.weight", "hc_attn_scale"),
    ("hc_ffn_fn.weight", "hc_ffn_fn"),
    ("hc_ffn_base.weight", "hc_ffn_base"),
    ("hc_ffn_scale.weight", "hc_ffn_scale"),
    ("attn_norm.weight", "attn_norm.weight"),
    ("ffn_norm.weight", "ffn_norm.weight"),
    ("attn_sinks.weight", "attn.attn_sink"),
    ("attn_q_a.weight", "attn.wq_a.weight"),
    ("attn_q_b.weight", "attn.wq_b.weight"),
    ("attn_q_a_norm.weight", "attn.q_norm.weight"),
    ("attn_kv.weight", "attn.wkv.weight"),
    ("attn_kv_a_norm.weight", "attn.kv_norm.weight"),
    ("attn_output_a.weight", "attn.wo_a.weight"),
    ("attn_output_b.weight", "attn.wo_b.weight"),
    ("attn_compressor_kv.weight", "attn.compressor.wkv.weight"),
    (
        "attn_compressor_gate.weight",
        "attn.compressor.wgate.weight",
    ),
    ("attn_compressor_norm.weight", "attn.compressor.norm.weight"),
    ("indexer.attn_q_b.weight", "attn.indexer.wq_b.weight"),
    ("indexer.proj.weight", "attn.indexer.weights_proj.weight"),
    ("indexer.attn_k.weight", "attn.indexer.wk.weight"),
    ("indexer.k_norm.weight", "attn.indexer.k_norm.weight"),
    ("engram_kv.weight", "engram.wkv.weight"),
    ("engram_gate.weight", ENGRAM_GATE),
    ("ffn_gate_inp.weight", "ffn.gate.weight"),
    ("exp_probs_b.bias", "ffn.gate.bias"),
    ("exp_probs_b_vl.bias", "ffn.gate.bias_vl"),
    ("ffn_gate_shexp.weight", "ffn.shared_experts.w1.weight"),
    ("ffn_down_shexp.weight", "ffn.shared_experts.w2.weight"),
    ("ffn_up_shexp.weight", "ffn.shared_experts.w3.weight"),
];

const NAMES: GgufNames = GgufNames {
    global: GLOBAL,
    layer: LAYER,
    in_f32: &["hc_attn_fn.weight", "hc_ffn_fn.weight"],
    widened: &[],
    expert_stacks: &[
        ("ffn_gate_exps.weight", "w1"),
        ("ffn_down_exps.weight", "w2"),
        ("ffn_up_exps.weight", "w3"),
    ],
};

/// Maps the tensors of `gguf` to those of a checkpoint of `config`.
pub fn map_gguf_tensors(
    gguf: &Gguf,
    config: &DeepSeekV41Config,
) -> Result<GgufTensorMap, ModelError> {
    let text = &config.text;
    let mut map = match NAMES.map(gguf, text.num_hidden_layers, text.n_routed_experts) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    if text.engram_layer_ids.is_empty() {
        return Ok(map);
    }
    let holder = gguf.tensor_path(JOINED_TABLES).or(gguf.paths().next());
    let path = holder.map(Path::to_path_buf).unwrap_or_default();
    let Some(joined) = gguf.tensor(JOINED_TABLES) else {
        return Err(GgufSettingsError::MissingTensor {
            path,
            tensor: JOINED_TABLES.to_owned(),
        }
        .into());
    };
    map.unused.retain(|name| name != JOINED_TABLES);
    let mut first = 0_u64;
    for (layer, rows) in text
        .engram_layer_ids
        .iter()
        .zip(&text.engram_num_embeddings)
    {
        map.views.push(GgufView {
            name: format!("layers.{layer}.engram.embed.weight"),
            source: JOINED_TABLES.to_owned(),
            layout: GgufLayout::RowsInF32 {
                first,
                count: *rows,
            },
        });
        first = first.saturating_add(*rows);
    }
    // More or fewer rows would shift the tables against the hash.
    let shape = [first, u64::from(text.engram_head_dim)];
    if joined.shape() != shape || !joined.ggml_type().decodes_to_f32() {
        return Err(GgufSettingsError::TensorStorage {
            path,
            tensor: JOINED_TABLES.to_owned(),
            ggml_type: joined.ggml_type().name(),
            shape: joined.shape().to_vec(),
            expected: format!("expected F32, BF16, Q8_0 or Q5_K of shape {shape:?}"),
        }
        .into());
    }
    Ok(map)
}

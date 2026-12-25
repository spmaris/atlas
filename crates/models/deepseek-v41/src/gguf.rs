//! Tensor names of a DeepSeek V4.1 GGUF file, as llama.cpp's converter writes
//! them.
//!
//! The map is not enough to run such a file yet. Two kinds of Engram tensors
//! have no counterpart in the published checkpoint, so the plan has no place
//! for them; [`map_gguf_tensors`] lists them as unused:
//!
//! * `per_layer_token_embd.weight` holds the tables of all Engram layers, one
//!   after the other, as one matrix of Q8_0 or BF16 rows. The plan declares one
//!   E4M3 table with a scale tensor per layer.
//! * `blk.N.engram_gate.weight` is the product `engram.q_weight *
//!   engram.k_weight`, which cannot be taken apart again.

use atlas_checkpoint::Gguf;
use atlas_model_api::{GgufName, GgufNames, GgufTensorMap, ModelError};

/// `general.architecture` of DeepSeek V4.1 files.
pub const ARCHITECTURE: &str = "deepseek41";

const GLOBAL: &[GgufName] = &[
    ("token_embd.weight", "embed.weight"),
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

/// Maps the tensors of `gguf`, of which the first `layers` blocks are executed
/// and each stack holds `experts` experts.
pub fn map_gguf_tensors(
    gguf: &Gguf,
    layers: u32,
    experts: u32,
) -> Result<GgufTensorMap, ModelError> {
    NAMES.map(gguf, layers, experts)
}

use serde_json::{Value, json};

use super::config::Qwen4Config;

mod attention;
mod gdn;
mod hyper;
mod indexer;
mod math;
mod moe;
mod norms;
mod packed;
mod ple;
mod synthetic_model;

/// A tiny but structurally complete `config.json`; `mutate` edits its
/// `text_config` before it is serialised.
pub(super) fn tiny_config_json(mutate: &dyn Fn(&mut Value)) -> String {
    let mut text = json!({
        "hidden_act": "silu",
        "output_gate_type": "sigmoid",
        "num_hidden_layers": 2,
        "layer_types": ["linear_attention", "indexed_attention"],
        "rope_parameters": {"partial_rotary_factor": 0.5, "rope_theta": 10000},
        "head_dim": 4,
        "ple_layer_ids": [2],
        "eos_token_id": 5,
        "vocab_size": 64,
        "hidden_size": 4,
        "hc_count": 2,
        "hc_lowrank": 2,
        "rms_norm_eps": 1e-6,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "linear_num_key_heads": 1,
        "linear_num_value_heads": 2,
        "linear_key_head_dim": 2,
        "linear_value_head_dim": 2,
        "linear_conv_kernel_dim": 4,
        "num_experts": 3,
        "num_experts_per_tok": 2,
        "norm_topk_prob": true,
        "moe_intermediate_size": 2,
        "shared_expert_intermediate_size": 2,
        "ple_embed_dim": 32,
        "ple_conv_kernel_size": 4,
        "ngram_size": 3,
        "heads_per_ngram": 8,
        "ngram_vocab_size_base": 100,
        "split_ngram_parts": 4,
        "seed": 1234,
        "indexer_n_heads": 2,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 4,
        "indexer_compress_ratio": 2,
        "indexer_budget": 4,
        "max_position_embeddings": 12
    });
    mutate(&mut text);
    json!({"text_config": text}).to_string()
}

pub(super) fn tiny_config(mutate: &dyn Fn(&mut Value)) -> Qwen4Config {
    Qwen4Config::from_json(&tiny_config_json(mutate)).expect("tiny config parses")
}

pub(super) fn close(a: f32, b: f32, tol: f32) -> bool {
    (a - b).abs() <= tol * (1.0 + b.abs())
}

pub(super) fn assert_close(a: &[f32], b: &[f32], tol: f32) {
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(b) {
        assert!(close(*x, *y, tol), "{a:?} != {b:?}");
    }
}

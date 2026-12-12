use std::fs;

use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_model_qwen4::{Qwen4Config, tensor_inventory};
use atlas_testkit::ok as require_ok;

pub fn tiny_config_json() -> serde_json::Value {
    serde_json::json!({
        "text_config": {
            "hidden_size": 8,
            "num_hidden_layers": 4,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "vocab_size": 16,
            "eos_token_id": 15,
            "pad_token_id": null,
            "rms_norm_eps": 1e-6,
            "dtype": "bfloat16",
            "hidden_act": "silu",
            "output_gate_type": "sigmoid",
            "tie_word_embeddings": false,
            "attention_bias": false,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "rope_parameters": {"rope_theta": 10000, "partial_rotary_factor": 0.5, "rope_type": "default"},
            "indexer_n_heads": 2,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 8,
            "indexer_budget": 8,
            "indexer_compress_ratio": 4,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 4,
            "linear_num_key_heads": 2,
            "linear_value_head_dim": 4,
            "linear_num_value_heads": 4,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 4,
            "shared_expert_intermediate_size": 4,
            "norm_topk_prob": true,
            "hc_count": 2,
            "hc_lowrank": 3,
            "ple_layer_ids": [2],
            "ple_embed_dim": 8,
            "ple_conv_kernel_size": 4,
            "ngram_size": 3,
            "heads_per_ngram": 2,
            "ngram_vocab_size_base": 10,
            "make_ngram_vocab_size_divisible_by": 4,
            "split_ngram_parts": 2,
            "seed": 1234
        }
    })
}

pub fn parse(value: &serde_json::Value) -> Qwen4Config {
    require_ok(serde_json::from_value(value.clone()))
}

pub fn tiny_config() -> Qwen4Config {
    parse(&tiny_config_json())
}

/// Writes zero-filled tensors of the given `(name, dtype, shape)` into one
/// safetensors file and indexes it.
pub fn checkpoint(tensors: &[(String, &str, Vec<u64>)]) -> (tempfile::TempDir, CheckpointIndex) {
    let directory = require_ok(tempfile::tempdir());
    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    let mut offset = 0_u64;
    for (name, dtype, shape) in tensors {
        let width = match *dtype {
            "I64" => 8,
            "F32" => 4,
            "U8" | "I8" | "F8_E4M3" => 1,
            _ => 2,
        };
        let byte_len = shape.iter().product::<u64>() * width;
        header.insert(
            name.clone(),
            serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + byte_len]}),
        );
        offset += byte_len;
        payload.extend(std::iter::repeat_n(0_u8, byte_len as usize));
    }
    let header = require_ok(serde_json::to_vec(&header));
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(&header);
    bytes.extend_from_slice(&payload);
    let path = directory.path().join("model.safetensors");
    require_ok(fs::write(&path, bytes));
    let index = require_ok(CheckpointIndex::open(CheckpointSource::SingleFile(path)));
    (directory, index)
}

/// The draft head's checkpoint tensors for `config`: the trunk's last layer and
/// stream mixer renamed under `mtp.`, plus the input fusion tensors.
#[allow(dead_code, reason = "not every test binary builds a draft head")]
pub fn mtp_tensors(config: &Qwen4Config) -> Vec<(String, &'static str, Vec<u64>)> {
    let hidden = u64::from(config.hidden_size());
    let width = u64::from(config.hyper_connection_streams()) * hidden;
    let layer = format!("model.language_model.layers.{}.", config.layers() - 1);
    let mixer = "model.language_model.hyper_connection_mixer.";
    let mut tensors = vec![
        (
            "mtp.fc_embedding.weight".to_owned(),
            "BF16",
            vec![hidden, hidden],
        ),
        (
            "mtp.fc_hidden.weight".to_owned(),
            "BF16",
            vec![hidden, hidden],
        ),
        (
            "mtp.pre_fc_norm_embedding.weight".to_owned(),
            "BF16",
            vec![hidden],
        ),
        (
            "mtp.pre_fc_norm_hidden.weight".to_owned(),
            "BF16",
            vec![width],
        ),
    ];
    for entry in require_ok(tensor_inventory(config)) {
        let renamed = match (
            entry.name().strip_prefix(&layer),
            entry.name().strip_prefix(mixer),
        ) {
            (Some(rest), _) => format!("mtp.layers.0.{rest}"),
            (None, Some(rest)) => format!("mtp.hyper_connection_mixer.{rest}"),
            (None, None) => continue,
        };
        tensors.push((renamed, "BF16", entry.shape().to_vec()));
    }
    tensors
}

//! A tiny pseudo-random Qwen4 checkpoint on disk: the same tensors the model
//! adapter declares, readable by both the runtime and the oracle.

use std::path::Path;

use atlas_core::StoredDType;
use atlas_models::qwen4::{Qwen4Config, Qwen4ExpertFormat, tensor_inventory_for};
use atlas_oracle::formats::f32_to_bf16_bits;
use atlas_oracle::qwen4::Qwen4Config as OracleConfig;
use atlas_oracle::qwen4::ple_hash::PleHash;
use atlas_oracle::safetensors::{TensorSpec, write_safetensors};

const SHARD: &str = "model-00001-of-00001.safetensors";
const PACK_MANIFEST: &str = r#"{"schema":"atlas.qwen4-q4-pack/v1","quantization":{"value_format":"e2m1","block_size":16,"scale_dtype":"F8_E4M3","tensor_scale":true}}"#;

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

/// Writes `config.json`, one shard and the shard index of the tiny model into
/// `directory`. Weights come from a fixed-seed generator, so every run sees
/// the same checkpoint.
pub fn write_tiny_qwen4_checkpoint(directory: &Path) -> Result<(), String> {
    write_qwen4_checkpoint(directory, &tiny_config_json())
}

/// `write_tiny_qwen4_checkpoint` for an edited tiny config.
pub fn write_qwen4_checkpoint(directory: &Path, json: &serde_json::Value) -> Result<(), String> {
    write_checkpoint(directory, json, Qwen4ExpertFormat::Bf16)
}

/// `write_qwen4_checkpoint` with the routed experts in the `qwen4-q4/v1` pack
/// layout and its `quant_manifest.json`. Hidden and expert intermediate sizes
/// of `json` must be multiples of 16.
pub fn write_packed_qwen4_checkpoint(
    directory: &Path,
    json: &serde_json::Value,
) -> Result<(), String> {
    write_checkpoint(directory, json, Qwen4ExpertFormat::PackedE2m1)?;
    std::fs::write(directory.join("quant_manifest.json"), PACK_MANIFEST).map_err(|e| e.to_string())
}

fn write_checkpoint(
    directory: &Path,
    json: &serde_json::Value,
    format: Qwen4ExpertFormat,
) -> Result<(), String> {
    let config: Qwen4Config = serde_json::from_value(json.clone()).map_err(|e| e.to_string())?;
    let text = json.to_string();
    let oracle = OracleConfig::from_json(&text).map_err(|e| format!("{e:?}"))?;
    let hash = PleHash::new(&oracle, 0);
    let entries = tensor_inventory_for(&config, format).map_err(|e| e.to_string())?;
    let mut seed = 7_u64;
    let mut specs = Vec::new();
    for entry in &entries {
        let shape: Vec<usize> = entry.shape().iter().map(|d| *d as usize).collect();
        let count: usize = shape.iter().product();
        let name = entry.name();
        let spec = match entry.dtype() {
            StoredDType::I64 => {
                let values = if name.ends_with("layer_multipliers") {
                    &hash.multipliers
                } else if name.ends_with("ngram_heads_vocab_sizes") {
                    &hash.head_sizes
                } else if name.ends_with("ngram_heads_offsets") {
                    &hash.head_offsets
                } else {
                    return Err(format!("unexpected I64 tensor {name}"));
                };
                let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
                TensorSpec::new(name, "I64", shape, bytes)
            }
            StoredDType::Bf16 => {
                let scale = if name.contains("norm") {
                    0.2
                } else if name.contains("experts") || name.contains("shared_expert") {
                    0.5
                } else {
                    1.0
                };
                let mut bytes = Vec::with_capacity(count * 2);
                for _ in 0..count {
                    seed = seed
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let unit = ((seed >> 40) as f32 / (1_u64 << 24) as f32) - 0.5;
                    bytes.extend(f32_to_bf16_bits(unit * scale).to_le_bytes());
                }
                TensorSpec::new(name, "BF16", shape, bytes)
            }
            // Any code is a finite E2M1 value.
            StoredDType::U8 => {
                TensorSpec::new(name, "U8", shape, random_bytes(&mut seed, count, 0xFF, 0))
            }
            // Exponent field 2..=7 (scales near 2^-5..1), never the NaN code.
            StoredDType::F8E4M3 => TensorSpec::new(
                name,
                "F8_E4M3",
                shape,
                random_bytes(&mut seed, count, 0x2F, 0x10),
            ),
            StoredDType::F32 => {
                TensorSpec::new(name, "F32", shape, 0.25_f32.to_le_bytes().repeat(count))
            }
            other => return Err(format!("unexpected dtype {other:?} for {name}")),
        };
        specs.push(spec);
    }
    write_safetensors(&directory.join(SHARD), &specs).map_err(|e| format!("{e:?}"))?;
    let map: serde_json::Map<String, serde_json::Value> = specs
        .iter()
        .map(|t| (t.name.clone(), SHARD.into()))
        .collect();
    let index = serde_json::json!({ "weight_map": map });
    std::fs::write(
        directory.join("model.safetensors.index.json"),
        index.to_string(),
    )
    .map_err(|e| e.to_string())?;
    std::fs::write(directory.join("config.json"), text).map_err(|e| e.to_string())
}

/// `count` bytes of `(random & mask) | or`.
fn random_bytes(seed: &mut u64, count: usize, mask: u8, or: u8) -> Vec<u8> {
    (0..count)
        .map(|_| {
            *seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((*seed >> 40) as u8 & mask) | or
        })
        .collect()
}

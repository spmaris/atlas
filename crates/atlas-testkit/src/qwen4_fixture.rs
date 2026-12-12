//! A tiny pseudo-random Qwen4 checkpoint on disk: the same tensors the model
//! adapter declares, readable by both the runtime and the oracle.

use std::path::Path;

use atlas_core::StoredDType;
use atlas_models::qwen4::{
    Qwen4Config, Qwen4DenseInt8, Qwen4ExpertFormat, draft_tensor_inventory_with_int8,
    tensor_inventory, tensor_inventory_with_int8,
};
use atlas_oracle::formats::f32_to_bf16_bits;
use atlas_oracle::qwen4::Qwen4Config as OracleConfig;
use atlas_oracle::qwen4::ple_hash::PleHash;
use atlas_oracle::safetensors::{TensorSpec, write_safetensors};

const SHARD: &str = "model-00001-of-00001.safetensors";
/// Name fragments of the dense matrices the model may store as int8.
const INT8_FRAGMENTS: [&str; 14] = [
    "in_proj_qkv",
    "in_proj_z",
    "linear_attn.out_proj",
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "index_qk_proj",
    "input_mix_weight",
    "mlp.gate",
    "shared_expert.",
    "key_proj",
    "value_proj",
    "lm_head",
];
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
    write_checkpoint(
        directory,
        json,
        Qwen4ExpertFormat::Bf16,
        &Qwen4DenseInt8::none(),
        false,
    )
    .map(drop)
}

/// `write_qwen4_checkpoint` with the `mtp.` draft head as well. `view` gets
/// the oracle's view of the head: the trunk's last layer and stream mixer
/// replaced by the head's, and the head's input tensors.
pub fn write_draft_qwen4_checkpoint(
    directory: &Path,
    view: &Path,
    json: &serde_json::Value,
) -> Result<(), String> {
    let specs = write_checkpoint(
        directory,
        json,
        Qwen4ExpertFormat::Bf16,
        &Qwen4DenseInt8::none(),
        true,
    )?;
    let config: Qwen4Config = serde_json::from_value(json.clone()).map_err(|e| e.to_string())?;
    let layer = format!("model.language_model.layers.{}.", config.layers() - 1);
    let mixer = "model.language_model.hyper_connection_mixer.";
    let head = |name: &str| match (name.strip_prefix(&layer), name.strip_prefix(mixer)) {
        (Some(rest), _) => Some(format!("mtp.layers.0.{rest}")),
        (None, Some(rest)) => Some(format!("mtp.hyper_connection_mixer.{rest}")),
        (None, None) => None,
    };
    let mut by_name = specs
        .iter()
        .map(|spec| (spec.name.clone(), spec))
        .collect::<std::collections::BTreeMap<_, _>>();
    let mut out = Vec::new();
    for spec in &specs {
        let name = spec.name.as_str();
        if name.starts_with("mtp.") {
            if name.starts_with("mtp.fc_") || name.starts_with("mtp.pre_fc_") {
                out.push(spec.clone());
            }
            continue;
        }
        match head(name).and_then(|source| by_name.remove(source.as_str())) {
            Some(source) => out.push(TensorSpec {
                name: spec.name.clone(),
                ..source.clone()
            }),
            None => out.push(spec.clone()),
        }
    }
    write_specs(view, &out, &json.to_string())
}

/// `write_qwen4_checkpoint` with every eligible dense matrix stored as
/// `{base}.qweight` I8 codes and `{base}.scales` row scales whose base name
/// contains one of `only` (all of them when `only` is empty).
pub fn write_int8_qwen4_checkpoint(
    directory: &Path,
    json: &serde_json::Value,
    only: &[&str],
) -> Result<(), String> {
    let config: Qwen4Config = serde_json::from_value(json.clone()).map_err(|e| e.to_string())?;
    let bases = tensor_inventory(&config)
        .map_err(|e| e.to_string())?
        .iter()
        .filter_map(|entry| entry.name().strip_suffix(".weight").map(str::to_owned))
        .filter(|base| INT8_FRAGMENTS.iter().any(|part| base.contains(part)))
        .filter(|base| only.is_empty() || only.iter().any(|part| base.contains(part)))
        .collect::<Vec<_>>();
    let int8 = Qwen4DenseInt8::from_bases(bases);
    write_checkpoint(directory, json, Qwen4ExpertFormat::Bf16, &int8, false).map(drop)
}

/// `write_qwen4_checkpoint` with the routed experts in the `qwen4-q4/v1` pack
/// layout and its `quant_manifest.json`. Hidden and expert intermediate sizes
/// of `json` must be multiples of 16.
pub fn write_packed_qwen4_checkpoint(
    directory: &Path,
    json: &serde_json::Value,
) -> Result<(), String> {
    write_checkpoint(
        directory,
        json,
        Qwen4ExpertFormat::PackedE2m1,
        &Qwen4DenseInt8::none(),
        false,
    )?;
    std::fs::write(directory.join("quant_manifest.json"), PACK_MANIFEST).map_err(|e| e.to_string())
}

fn write_checkpoint(
    directory: &Path,
    json: &serde_json::Value,
    format: Qwen4ExpertFormat,
    int8: &Qwen4DenseInt8,
    draft: bool,
) -> Result<Vec<TensorSpec>, String> {
    let config: Qwen4Config = serde_json::from_value(json.clone()).map_err(|e| e.to_string())?;
    let text = json.to_string();
    let oracle = OracleConfig::from_json(&text).map_err(|e| format!("{e:?}"))?;
    let hash = PleHash::new(&oracle, 0);
    let entries = match draft {
        true => draft_tensor_inventory_with_int8(&config, format, int8),
        false => tensor_inventory_with_int8(&config, format, int8),
    }
    .map_err(|e| e.to_string())?;
    let mut seed = 7_u64;
    let mut specs = Vec::new();
    let mut row_scales = std::collections::BTreeMap::new();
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
                let values = random_floats(&mut seed, name, count);
                let bytes = values
                    .iter()
                    .flat_map(|v| f32_to_bf16_bits(*v).to_le_bytes())
                    .collect();
                TensorSpec::new(name, "BF16", shape, bytes)
            }
            StoredDType::I8 => {
                let values = random_floats(&mut seed, name, count);
                let (codes, scales) = quantize_rows(&values, shape[1]);
                row_scales.insert(name.replace(".qweight", ".scales"), scales);
                TensorSpec::new(name, "I8", shape, codes.iter().map(|q| *q as u8).collect())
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
    for spec in &mut specs {
        if let Some(scales) = row_scales.get(&spec.name) {
            spec.bytes = scales.iter().flat_map(|v| v.to_le_bytes()).collect();
        }
    }
    write_specs(directory, &specs, &text)?;
    Ok(specs)
}

fn write_specs(directory: &Path, specs: &[TensorSpec], text: &str) -> Result<(), String> {
    write_safetensors(&directory.join(SHARD), specs).map_err(|e| format!("{e:?}"))?;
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

/// `count` pseudo-random weights scaled by what the tensor `name` is.
fn random_floats(seed: &mut u64, name: &str, count: usize) -> Vec<f32> {
    let scale = if name.contains("norm") {
        0.2
    } else if name.contains("experts") || name.contains("shared_expert") {
        0.5
    } else {
        1.0
    };
    (0..count)
        .map(|_| {
            *seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((*seed >> 40) as f32 / (1_u64 << 24) as f32) - 0.5) * scale
        })
        .collect()
}

/// Per-row int8 codes and scales: `s = absmax / 127`, `q = clamp(round_half_even(w / s), -127, 127)`;
/// an all-zero row has scale 0 and codes 0.
fn quantize_rows(values: &[f32], cols: usize) -> (Vec<i8>, Vec<f32>) {
    let mut codes = Vec::with_capacity(values.len());
    let mut scales = Vec::new();
    for row in values.chunks(cols) {
        let scale = row.iter().fold(0.0_f32, |m, v| m.max(v.abs())) / 127.0;
        scales.push(scale);
        codes.extend(row.iter().map(|v| match scale == 0.0 {
            true => 0,
            false => (v / scale).round_ties_even().clamp(-127.0, 127.0) as i8,
        }));
    }
    (codes, scales)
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

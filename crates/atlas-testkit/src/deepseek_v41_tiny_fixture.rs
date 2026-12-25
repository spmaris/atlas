//! A tiny pseudo-random DeepSeek-V4.1-Flash checkpoint on disk, with the
//! tensor names, types and scale layouts of the released text model.
//!
//! Ten layers repeat the released pattern in small:
//!
//! | Layer | Ratio | Rows and keys from | Selection from | Engram |
//! | ----- | ----- | ------------------ | -------------- | ------ |
//! | 0     | 0     |                    |                |        |
//! | 1     | 0     |                    |                | yes    |
//! | 2     | 2     | own                | own            |        |
//! | 3     | 2     | 2                  | 2              |        |
//! | 4     | 2     | own                | own            | yes    |
//! | 5     | 2     | 4                  | 4              |        |
//! | 6     | 1     | own                | own, publishes candidates |  |
//! | 7     | 1     | 6                  | 6              |        |
//! | 8     | 1     | 6                  | own, inside the candidates | |
//! | 9     | 1     | 6                  | 8              |        |
//!
//! `config.json` has the form of the official `inference/config.json`.

use std::path::Path;

use atlas_oracle::deepseek_v41::{DeepSeekV41Config, TokenClasses};
use atlas_oracle::formats::{e4m3_encode, f32_to_bf16_bits};
use atlas_oracle::safetensors::{INDEX_FILE, TensorSpec, write_safetensors};

/// File with the token classes, which the released model derives from its
/// tokenizer.
pub const TOKEN_CLASSES_FILE: &str = "engram_token_classes.json";
/// Tokens for a run in which every size limit of the tiny model takes effect.
pub const TINY_TOKENS: [u32; 41] = [
    3, 47, 17, 60, 5, 5, 45, 9, 0, 14, 62, 2, 31, 8, 11, 44, 4, 6, 53, 13, 15, 21, 1, 10, 3, 47,
    17, 60, 38, 33, 12, 29, 41, 14, 2, 50, 26, 8, 19, 7, 35,
];
const SEED: u64 = 0x0DE4_5EE4;
/// Tokens from here on share the class of the token this much lower.
const CLASSES: u32 = 40;

pub fn tiny_config_json() -> serde_json::Value {
    serde_json::json!({
        "vocab_size": 64,
        "dim": 160,
        "moe_inter_dim": 96,
        "n_layers": 10,
        "n_mtp_layers": 0,
        "n_heads": 4,
        "n_routed_experts": 8,
        "n_shared_experts": 1,
        "n_activated_experts": 3,
        "score_func": "sqrtsoftplus",
        "route_scale": 1.5,
        "swiglu_limit": 10.0,
        "q_lora_rank": 64,
        "head_dim": 64,
        "rope_head_dim": 32,
        "norm_eps": 1e-20,
        "o_groups": 2,
        "o_lora_rank": 32,
        "window_size": 8,
        "compress_ratios": [0, 0, 2, 2, 2, 2, 1, 1, 1, 1],
        "kv_source_layers": [2, 4, 6],
        "index_source_layers": [2, 4, 6, 8],
        "original_seq_len": 65536,
        "rope_theta": 10000,
        "compress_rope_theta": 160000,
        "rope_factor": 16,
        "beta_fast": 32,
        "beta_slow": 1,
        "index_n_heads": 4,
        "index_head_dim": 64,
        "index_topk": 4,
        "candidate_source_layer": 6,
        "candidate_topk_blocks": 3,
        "candidate_block_size": 2,
        "hc_mult": 4,
        "hc_sinkhorn_iters": 20,
        "hc_eps": 1e-6,
        "engram_layer_ids": [1, 4],
        "engram_vocab_size": 50,
        "engram_num_embeddings": [384, 552],
        "engram_max_ngram_size": 4,
        "engram_n_heads": 2,
        "engram_head_dim": 64,
        "engram_pad_id": 2,
        "engram_compressed_vocab_size": CLASSES,
        "dtype": "fp8",
        "expert_dtype": "fp4",
        "vision_n_layers": 0
    })
}

/// Several tokens share a class, as differently written words do.
pub fn tiny_token_classes(vocab_size: usize) -> TokenClasses {
    TokenClasses {
        class_of_token: (0..vocab_size as u32)
            .map(|token| token % CLASSES)
            .collect(),
    }
}

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `-1..1`.
    fn uniform(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1_u64 << 23) as f32 - 1.0
    }
}

struct Tensors {
    rng: Rng,
    specs: Vec<TensorSpec>,
}

impl Tensors {
    fn new(seed: u64) -> Self {
        Self {
            rng: Rng(seed),
            specs: Vec::new(),
        }
    }

    fn push(&mut self, name: String, dtype: &'static str, shape: &[usize], bytes: Vec<u8>) {
        self.specs
            .push(TensorSpec::new(&name, dtype, shape.to_vec(), bytes));
    }

    fn bf16(&mut self, name: String, shape: &[usize], center: f32, spread: f32) {
        let count: usize = shape.iter().product();
        let bytes = (0..count)
            .flat_map(|_| f32_to_bf16_bits(center + spread * self.rng.uniform()).to_le_bytes())
            .collect();
        self.push(name, "BF16", shape, bytes);
    }

    fn f32(&mut self, name: String, shape: &[usize], center: f32, spread: f32) {
        let count: usize = shape.iter().product();
        let bytes = (0..count)
            .flat_map(|_| (center + spread * self.rng.uniform()).to_le_bytes())
            .collect();
        self.push(name, "F32", shape, bytes);
    }

    /// E8M0 scales around `scale`, each off by a factor of a half, one or
    /// two, so that a wrong scale index changes the result.
    fn scales(&mut self, name: String, shape: &[usize], scale: f32) {
        let exponent = scale.log2().round() as i32 + 127;
        let count: usize = shape.iter().product();
        let bytes = (0..count)
            .map(|_| (exponent + (self.rng.next_u64() % 3) as i32 - 1) as u8)
            .collect();
        self.push(name, "F8_E8M0", shape, bytes);
    }

    /// FP8 with one scale per 32 x 32 block. An input with entries around 1
    /// gives outputs around `gain`.
    fn fp8(&mut self, name: String, out: usize, inp: usize, gain: f32) {
        let codes = (0..out * inp)
            .map(|_| e4m3_encode(8.0 * self.rng.uniform()))
            .collect();
        self.push(format!("{name}.weight"), "F8_E4M3", &[out, inp], codes);
        self.scales(
            format!("{name}.scale"),
            &[out.div_ceil(32), inp.div_ceil(32)],
            gain / (4.6 * (inp as f32).sqrt()),
        );
    }

    /// FP4, two codes per byte, with one scale per row and 32 columns.
    fn fp4(&mut self, name: String, out: usize, inp: usize, gain: f32) {
        let codes = (0..out * inp / 2)
            .map(|_| self.rng.next_u64() as u8)
            .collect();
        self.push(format!("{name}.weight"), "I8", &[out, inp / 2], codes);
        self.scales(
            format!("{name}.scale"),
            &[out, inp / 32],
            gain / (2.9 * (inp as f32).sqrt()),
        );
    }
}

fn attention_tensors(tensors: &mut Tensors, config: &DeepSeekV41Config, layer: usize) {
    let prefix = format!("layers.{layer}.attn");
    let (dim, rank, head_dim) = (config.dim, config.q_lora_rank, config.head_dim);
    let o_rank = config.o_groups * config.o_lora_rank;
    let heads_width = config.n_heads * head_dim;
    tensors.f32(format!("{prefix}.attn_sink"), &[config.n_heads], 0.0, 2.0);
    tensors.bf16(format!("{prefix}.q_norm.weight"), &[rank], 1.0, 0.3);
    tensors.bf16(format!("{prefix}.kv_norm.weight"), &[head_dim], 1.0, 0.3);
    tensors.fp8(format!("{prefix}.wq_a"), rank, dim, 1.0);
    tensors.fp8(format!("{prefix}.wq_b"), heads_width, rank, 2.0);
    tensors.fp8(format!("{prefix}.wkv"), head_dim, dim, 1.0);
    let wo_a_inp = heads_width / config.o_groups;
    tensors.fp8(format!("{prefix}.wo_a"), o_rank, wo_a_inp, 1.0);
    tensors.fp8(format!("{prefix}.wo_b"), dim, o_rank, 1.0);
    let index = format!("{prefix}.indexer");
    let width = config.index_head_dim;
    if config.kv_source_layers.contains(&layer) {
        let compressor = format!("{prefix}.compressor");
        let spread = 1.7 / (dim as f32).sqrt();
        tensors.bf16(
            format!("{compressor}.wkv.weight"),
            &[head_dim, dim],
            0.0,
            spread,
        );
        if config.compress_ratios[layer] > 1 {
            tensors.bf16(
                format!("{compressor}.wgate.weight"),
                &[head_dim, dim],
                0.0,
                spread,
            );
        }
        tensors.bf16(format!("{compressor}.norm.weight"), &[head_dim], 1.0, 0.3);
        let spread = 1.7 / (head_dim as f32).sqrt();
        tensors.bf16(
            format!("{index}.wk.weight"),
            &[width, head_dim],
            0.0,
            spread,
        );
        tensors.bf16(format!("{index}.k_norm.weight"), &[width], 1.0, 0.3);
    }
    if config.index_source_layers.contains(&layer) {
        let heads = config.index_n_heads;
        tensors.fp8(format!("{index}.wq_b"), heads * width, rank, 1.0);
        let spread = 1.7 / (dim as f32).sqrt();
        tensors.bf16(
            format!("{index}.weights_proj.weight"),
            &[heads, dim],
            0.0,
            spread,
        );
    }
}

fn moe_tensors(tensors: &mut Tensors, config: &DeepSeekV41Config, layer: usize) {
    let prefix = format!("layers.{layer}.ffn");
    let (dim, inner, experts) = (config.dim, config.moe_inter_dim, config.n_routed_experts);
    let spread = 2.5 / (dim as f32).sqrt();
    tensors.bf16(
        format!("{prefix}.gate.weight"),
        &[experts, dim],
        0.0,
        spread,
    );
    tensors.f32(format!("{prefix}.gate.bias"), &[experts], 0.0, 0.3);
    // For image tokens only, so a text model must leave it out.
    tensors.f32(format!("{prefix}.gate.bias_vl"), &[experts], 0.0, 0.3);
    for expert in 0..experts {
        let expert = format!("{prefix}.experts.{expert}");
        tensors.fp4(format!("{expert}.w1"), inner, dim, 4.0);
        tensors.fp4(format!("{expert}.w2"), dim, inner, 0.15);
        tensors.fp4(format!("{expert}.w3"), inner, dim, 4.0);
    }
    let shared = format!("{prefix}.shared_experts");
    tensors.fp8(format!("{shared}.w1"), inner, dim, 4.0);
    tensors.fp8(format!("{shared}.w2"), dim, inner, 0.1);
    tensors.fp8(format!("{shared}.w3"), inner, dim, 4.0);
}

fn layer_tensors(tensors: &mut Tensors, config: &DeepSeekV41Config, layer: usize) {
    attention_tensors(tensors, config, layer);
    moe_tensors(tensors, config, layer);
    let state = config.hc_mult * config.dim;
    let mixes = config.mix_width();
    for (hc, norm) in [("hc_attn", "attn_norm"), ("hc_ffn", "ffn_norm")] {
        let prefix = format!("layers.{layer}.{hc}");
        let spread = 1.7 / (state as f32).sqrt();
        tensors.f32(format!("{prefix}_fn"), &[mixes, state], 0.0, spread);
        tensors.f32(format!("{prefix}_base"), &[mixes], 0.0, 1.0);
        tensors.f32(format!("{prefix}_scale"), &[3], 1.0, 0.5);
        tensors.bf16(
            format!("layers.{layer}.{norm}.weight"),
            &[config.dim],
            1.0,
            0.3,
        );
    }
}

fn engram_tensors(tensors: &mut Tensors, config: &DeepSeekV41Config) {
    let engram = match &config.engram {
        Some(engram) => engram,
        None => return,
    };
    for (layer, rows) in engram.layer_ids.iter().zip(&engram.num_embeddings) {
        let prefix = format!("layers.{layer}.engram");
        let width = engram.head_dim;
        let codes = (0..rows * width)
            .map(|_| e4m3_encode(8.0 * tensors.rng.uniform()))
            .collect();
        tensors.push(
            format!("{prefix}.embed.weight"),
            "F8_E4M3",
            &[*rows, width],
            codes,
        );
        tensors.scales(format!("{prefix}.embed.scale"), &[*rows, width / 32], 0.25);
        let out = config.dim * (config.hc_mult + 1);
        tensors.fp8(
            format!("{prefix}.wkv"),
            out,
            engram.rows_per_token() * width,
            1.0,
        );
        let weights = [config.hc_mult, config.dim];
        tensors.bf16(format!("{prefix}.q_weight"), &weights, 1.0, 0.8);
        tensors.bf16(format!("{prefix}.k_weight"), &weights, 1.0, 0.8);
    }
}

/// Every tensor of the tiny model, grouped by shard: the embedding, the
/// layers, the output head and the Engram tables lie apart, as released.
pub fn tiny_shards(config: &DeepSeekV41Config) -> Vec<Vec<TensorSpec>> {
    let table = [config.vocab_size, config.dim];
    let mut embedding = Tensors::new(SEED);
    embedding.bf16("embed.weight".to_owned(), &table, 0.0, 1.0);
    let mut layers = Tensors::new(SEED + 1);
    for layer in 0..config.n_layers {
        layer_tensors(&mut layers, config, layer);
    }
    let mut head = Tensors::new(SEED + 2);
    head.bf16("norm.weight".to_owned(), &[config.dim], 1.0, 0.3);
    head.bf16("head.weight".to_owned(), &table, 0.0, 0.3);
    let mut engram = Tensors::new(SEED + 3);
    engram_tensors(&mut engram, config);
    [embedding, layers, head, engram]
        .into_iter()
        .map(|tensors| tensors.specs)
        .filter(|specs| !specs.is_empty())
        .collect()
}

/// Writes the config, the token classes, the shards and their index. The
/// weights come from a fixed seed, so every run sees the same checkpoint.
pub fn write_tiny_checkpoint(directory: &Path) -> Result<(), String> {
    write_checkpoint(directory, &tiny_config_json())
}

/// `write_tiny_checkpoint` for an edited tiny config.
pub fn write_checkpoint(directory: &Path, json: &serde_json::Value) -> Result<(), String> {
    let config = match DeepSeekV41Config::from_json(json) {
        Ok(config) => config,
        Err(error) => return Err(error.to_string()),
    };
    write_shards(directory, json, &config, &tiny_shards(&config))
}

/// Writes `shards` with their index, the config and the token classes.
pub fn write_shards(
    directory: &Path,
    json: &serde_json::Value,
    config: &DeepSeekV41Config,
    shards: &[Vec<TensorSpec>],
) -> Result<(), String> {
    let mut weight_map = serde_json::Map::new();
    let mut total_size = 0;
    for (index, specs) in shards.iter().enumerate() {
        let file = format!("model-{:05}-of-{:05}.safetensors", index + 1, shards.len());
        match write_safetensors(&directory.join(&file), specs) {
            Ok(()) => {}
            Err(error) => return Err(error.to_string()),
        }
        for spec in specs {
            total_size += spec.bytes.len();
            weight_map.insert(spec.name.clone(), serde_json::json!(file));
        }
    }
    let index = serde_json::json!({
        "metadata": {"total_size": total_size},
        "weight_map": weight_map,
    });
    let classes = tiny_token_classes(config.vocab_size).class_of_token;
    for (file, contents) in [
        ("config.json", json.clone()),
        (TOKEN_CLASSES_FILE, serde_json::json!(classes)),
        (INDEX_FILE, index),
    ] {
        match std::fs::write(directory.join(file), contents.to_string()) {
            Ok(()) => {}
            Err(error) => return Err(format!("write {file}: {error}")),
        }
    }
    Ok(())
}

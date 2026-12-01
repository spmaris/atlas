use std::path::Path;

use super::config::ModelArgs;
use super::error::OracleError;
use super::formats;
use super::safetensors::{TensorSpec, write_safetensors};

/// Tiny dimensions that still satisfy every block constraint: `act_quant`
/// widths of 128, KV non-RoPE dims of 64, FP4 blocks of 32. Layer 0 is a hash
/// layer without compression, layer 1 compresses at ratio 4 (with indexer),
/// layer 2 at ratio 128.
pub fn tiny_config_json() -> serde_json::Value {
    serde_json::json!({
        "vocab_size": 16,
        "dim": 128,
        "moe_inter_dim": 128,
        "n_layers": 3,
        "n_hash_layers": 1,
        "n_heads": 2,
        "n_routed_experts": 8,
        "n_shared_experts": 1,
        "n_activated_experts": 2,
        "score_func": "sqrtsoftplus",
        "route_scale": 1.5,
        "swiglu_limit": 10.0,
        "q_lora_rank": 128,
        "head_dim": 128,
        "rope_head_dim": 64,
        "o_groups": 2,
        "o_lora_rank": 128,
        "window_size": 8,
        "original_seq_len": 512,
        "rope_theta": 10000,
        "rope_factor": 16,
        "beta_fast": 32,
        "beta_slow": 1,
        "index_n_heads": 2,
        "index_head_dim": 128,
        "index_topk": 4,
        "hc_mult": 4,
        "hc_sinkhorn_iters": 20,
        "dtype": "fp8",
        "scale_fmt": "ue8m0",
        "expert_dtype": "fp4",
        "compress_rope_theta": 160000,
        "compress_ratios": [0, 4, 128, 0]
    })
}

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn uniform(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32 / (1_u64 << 23) as f32) - 1.0
    }
}

struct Builder {
    rng: Rng,
    tensors: Vec<TensorSpec>,
}

impl Builder {
    fn floats(&mut self, name: &str, shape: &[usize], amplitude: f32, offset: f32, bf16: bool) {
        let count: usize = shape.iter().product();
        let mut bytes = Vec::new();
        for _ in 0..count {
            let value = offset + amplitude * self.rng.uniform();
            if bf16 {
                bytes.extend_from_slice(&formats::f32_to_bf16_bits(value).to_le_bytes());
            } else {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
        }
        let dtype = if bf16 { "BF16" } else { "F32" };
        self.tensors
            .push(TensorSpec::new(name, dtype, shape.to_vec(), bytes));
    }

    fn fp8(&mut self, prefix: &str, out: usize, inp: usize) {
        let weight: Vec<u8> = (0..out * inp)
            .map(|_| formats::e4m3_encode(2.0 * self.rng.uniform()))
            .collect();
        self.tensors.push(TensorSpec::new(
            &format!("{prefix}.weight"),
            "F8_E4M3",
            vec![out, inp],
            weight,
        ));
        let scale_shape = vec![out.div_ceil(128), inp.div_ceil(128)];
        let scale_count: usize = scale_shape.iter().product();
        self.tensors.push(TensorSpec::new(
            &format!("{prefix}.scale"),
            "F8_E8M0",
            scale_shape,
            vec![123_u8; scale_count],
        ));
    }

    fn fp4(&mut self, prefix: &str, out: usize, inp: usize) {
        let packed: Vec<u8> = (0..out * inp / 2)
            .map(|_| (self.rng.next_u64() >> 32) as u8)
            .collect();
        self.tensors.push(TensorSpec::new(
            &format!("{prefix}.weight"),
            "I8",
            vec![out, inp / 2],
            packed,
        ));
        self.tensors.push(TensorSpec::new(
            &format!("{prefix}.scale"),
            "F8_E8M0",
            vec![out, inp / 32],
            vec![122_u8; out * inp / 32],
        ));
    }

    fn compressor(&mut self, prefix: &str, ratio: usize, head_dim: usize, dim: usize) {
        let coff = if ratio == 4 { 2 } else { 1 };
        self.floats(
            &format!("{prefix}.ape"),
            &[ratio, coff * head_dim],
            0.1,
            0.0,
            false,
        );
        self.floats(
            &format!("{prefix}.wkv.weight"),
            &[coff * head_dim, dim],
            0.1,
            0.0,
            true,
        );
        self.floats(
            &format!("{prefix}.wgate.weight"),
            &[coff * head_dim, dim],
            0.1,
            0.0,
            true,
        );
        self.floats(
            &format!("{prefix}.norm.weight"),
            &[head_dim],
            0.1,
            1.0,
            true,
        );
    }
}

pub fn tiny_tensors(args: &ModelArgs, seed: u64) -> Vec<TensorSpec> {
    let mut b = Builder {
        rng: Rng(seed | 1),
        tensors: Vec::new(),
    };
    let dim = args.dim;
    let hc = args.hc_mult;
    let mix_hc = args.mix_hc();
    b.floats("embed.weight", &[args.vocab_size, dim], 1.0, 0.0, true);
    b.floats("head.weight", &[args.vocab_size, dim], 0.5, 0.0, true);
    b.floats("norm.weight", &[dim], 0.1, 1.0, true);
    b.floats("hc_head_fn", &[hc, hc * dim], 0.02, 0.0, false);
    b.floats("hc_head_base", &[hc], 0.1, 0.0, false);
    b.floats("hc_head_scale", &[1], 0.1, 1.0, false);
    for layer in 0..args.n_layers {
        let p = format!("layers.{layer}");
        for site in ["attn", "ffn"] {
            b.floats(
                &format!("{p}.hc_{site}_fn"),
                &[mix_hc, hc * dim],
                0.02,
                0.0,
                false,
            );
            b.floats(&format!("{p}.hc_{site}_base"), &[mix_hc], 0.1, 0.0, false);
            b.floats(&format!("{p}.hc_{site}_scale"), &[3], 0.2, 0.6, false);
            b.floats(&format!("{p}.{site}_norm.weight"), &[dim], 0.1, 1.0, true);
        }
        let a = format!("{p}.attn");
        b.floats(&format!("{a}.attn_sink"), &[args.n_heads], 1.0, 0.0, false);
        b.fp8(&format!("{a}.wq_a"), args.q_lora_rank, dim);
        b.floats(
            &format!("{a}.q_norm.weight"),
            &[args.q_lora_rank],
            0.1,
            1.0,
            true,
        );
        b.fp8(
            &format!("{a}.wq_b"),
            args.n_heads * args.head_dim,
            args.q_lora_rank,
        );
        b.fp8(&format!("{a}.wkv"), args.head_dim, dim);
        b.floats(
            &format!("{a}.kv_norm.weight"),
            &[args.head_dim],
            0.1,
            1.0,
            true,
        );
        b.fp8(
            &format!("{a}.wo_a"),
            args.o_groups * args.o_lora_rank,
            args.n_heads * args.head_dim / args.o_groups,
        );
        b.fp8(&format!("{a}.wo_b"), dim, args.o_groups * args.o_lora_rank);
        let ratio = args.compress_ratios[layer];
        if ratio != 0 {
            b.compressor(&format!("{a}.compressor"), ratio, args.head_dim, dim);
            if ratio == 4 {
                b.fp8(
                    &format!("{a}.indexer.wq_b"),
                    args.index_n_heads * args.index_head_dim,
                    args.q_lora_rank,
                );
                b.floats(
                    &format!("{a}.indexer.weights_proj.weight"),
                    &[args.index_n_heads, dim],
                    0.1,
                    0.0,
                    true,
                );
                b.compressor(
                    &format!("{a}.indexer.compressor"),
                    ratio,
                    args.index_head_dim,
                    dim,
                );
            }
        }
        let f = format!("{p}.ffn");
        b.floats(
            &format!("{f}.gate.weight"),
            &[args.n_routed_experts, dim],
            0.3,
            0.0,
            true,
        );
        if layer < args.n_hash_layers {
            let mut bytes = Vec::new();
            for token in 0..args.vocab_size {
                for slot in 0..args.n_activated_experts {
                    let id = (token * (2 * slot + 1) + slot) % args.n_routed_experts;
                    bytes.extend_from_slice(&(id as i64).to_le_bytes());
                }
            }
            b.tensors.push(TensorSpec::new(
                &format!("{f}.gate.tid2eid"),
                "I64",
                vec![args.vocab_size, args.n_activated_experts],
                bytes,
            ));
        } else {
            b.floats(
                &format!("{f}.gate.bias"),
                &[args.n_routed_experts],
                0.1,
                0.0,
                false,
            );
        }
        for expert in 0..args.n_routed_experts {
            let e = format!("{f}.experts.{expert}");
            b.fp4(&format!("{e}.w1"), args.moe_inter_dim, dim);
            b.fp4(&format!("{e}.w3"), args.moe_inter_dim, dim);
            b.fp4(&format!("{e}.w2"), dim, args.moe_inter_dim);
        }
        let s = format!("{f}.shared_experts");
        b.fp8(&format!("{s}.w1"), args.moe_inter_dim, dim);
        b.fp8(&format!("{s}.w3"), args.moe_inter_dim, dim);
        b.fp8(&format!("{s}.w2"), dim, args.moe_inter_dim);
    }
    b.tensors
}

pub fn write_checkpoint(
    dir: &Path,
    config: &serde_json::Value,
    tensors: &[TensorSpec],
    shard_count: usize,
) -> Result<(), OracleError> {
    let shard_count = shard_count.max(1);
    let mut shards: Vec<Vec<TensorSpec>> = vec![Vec::new(); shard_count];
    let mut weight_map = serde_json::Map::new();
    for (index, tensor) in tensors.iter().enumerate() {
        let shard = index % shard_count;
        weight_map.insert(
            tensor.name.clone(),
            serde_json::json!(shard_file_name(shard, shard_count)),
        );
        shards[shard].push(tensor.clone());
    }
    for (shard, specs) in shards.iter().enumerate() {
        write_safetensors(&dir.join(shard_file_name(shard, shard_count)), specs)?;
    }
    let index = serde_json::json!({ "metadata": {}, "weight_map": weight_map });
    write_text(
        &dir.join("model.safetensors.index.json"),
        &index.to_string(),
    )?;
    if let Err(error) = std::fs::create_dir_all(dir.join("inference")) {
        return Err(OracleError::io("create config dir", &error));
    }
    write_text(
        &dir.join("inference").join("config.json"),
        &config.to_string(),
    )
}

fn shard_file_name(shard: usize, count: usize) -> String {
    format!("model-{:05}-of-{:05}.safetensors", shard + 1, count)
}

fn write_text(path: &Path, text: &str) -> Result<(), OracleError> {
    match std::fs::write(path, text) {
        Ok(()) => Ok(()),
        Err(error) => Err(OracleError::io("write file", &error)),
    }
}

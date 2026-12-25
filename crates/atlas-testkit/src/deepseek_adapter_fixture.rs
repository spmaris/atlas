//! The oracle reads the inference `config.json` of the checkpoint
//! (`ModelArgs`); the adapter reads an HF-style `config.json`. This file holds
//! the explicit key mapping between the two and writes both from one set of
//! numbers.
use std::path::PathBuf;

use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_core::ModelPlan;
use atlas_models::{
    ModelAdapter,
    deepseek_v4::{DeepSeekV4FlashAdapter, DeepSeekV4FlashConfig},
};

use crate::latent_fixture::ok;
use atlas_oracle::config::ModelArgs;
use atlas_oracle::safetensors::Checkpoint;
use atlas_oracle::synthetic;

pub struct AdapterTiny {
    pub dir: tempfile::TempDir,
    pub args: ModelArgs,
    pub oracle: Checkpoint,
    pub config: DeepSeekV4FlashConfig,
    manifest: PathBuf,
}

/// The oracle's tiny inference config with deliberately distinct epsilons, so
/// that wiring the wrong epsilon into any stage changes the logits: `norm_eps`
/// feeds every RMS norm and the `hc_pre`/`hc_head` mean-square, `hc_eps` only
/// the mHC sigmoid/softmax/Sinkhorn terms.
pub fn inference_config() -> serde_json::Value {
    let mut config = synthetic::tiny_config_json();
    config["norm_eps"] = serde_json::json!(1e-5);
    config["hc_eps"] = serde_json::json!(1e-7);
    config
}

/// `ModelArgs` (inference `config.json` keys) to the HF `config.json` keys the
/// adapter parses. The tiny checkpoint has no MTP tensors, so
/// `num_nextn_predict_layers` is 0 and `compress_ratios` covers the layers only.
pub fn hf_config(inference: &serde_json::Value, layers: usize) -> serde_json::Value {
    let ratios: Vec<serde_json::Value> = inference["compress_ratios"]
        .as_array()
        .map(|all| all.iter().take(layers).cloned().collect())
        .unwrap_or_default();
    serde_json::json!({
        "num_hidden_layers": inference["n_layers"],
        "n_routed_experts": inference["n_routed_experts"],
        "num_experts_per_tok": inference["n_activated_experts"],
        "n_shared_experts": inference["n_shared_experts"],
        "hidden_size": inference["dim"],
        "vocab_size": inference["vocab_size"],
        "num_nextn_predict_layers": 0,
        "moe_intermediate_size": inference["moe_inter_dim"],
        "num_hash_layers": inference["n_hash_layers"],
        "num_attention_heads": inference["n_heads"],
        "head_dim": inference["head_dim"],
        "qk_rope_head_dim": inference["rope_head_dim"],
        "q_lora_rank": inference["q_lora_rank"],
        "o_groups": inference["o_groups"],
        "o_lora_rank": inference["o_lora_rank"],
        "sliding_window": inference["window_size"],
        "compress_ratios": ratios,
        "index_n_heads": inference["index_n_heads"],
        "index_head_dim": inference["index_head_dim"],
        "index_topk": inference["index_topk"],
        "hc_mult": inference["hc_mult"],
        "hc_eps": inference["hc_eps"],
        "hc_sinkhorn_iters": inference["hc_sinkhorn_iters"],
        "rms_norm_eps": inference["norm_eps"],
        "scoring_func": inference["score_func"],
        "routed_scaling_factor": inference["route_scale"],
        "norm_topk_prob": true,
        "rope_theta": inference["rope_theta"],
        "compress_rope_theta": inference["compress_rope_theta"],
        "rope_scaling": {
            "type": "yarn",
            "factor": inference["rope_factor"],
            "original_max_position_embeddings": inference["original_seq_len"],
            "beta_fast": inference["beta_fast"],
            "beta_slow": inference["beta_slow"],
        },
        "swiglu_limit": inference["swiglu_limit"],
        "expert_dtype": inference["expert_dtype"],
        "quantization_config": {
            "weight_block_size": [128, 128],
            "scale_fmt": inference["scale_fmt"],
        },
    })
}

pub fn adapter_tiny(seed: u64) -> AdapterTiny {
    adapter_tiny_from(seed, inference_config())
}

pub fn adapter_tiny_window_only(seed: u64) -> AdapterTiny {
    let mut inference = inference_config();
    inference["compress_ratios"] = serde_json::json!([0, 0, 0, 0]);
    adapter_tiny_from(seed, inference)
}

/// The window-only checkpoint with layer 1 a compressor-only layer: compress
/// ratio 8, which the oracle gives no indexer (it keys that on ratio 4), so
/// the attention keys are the window rows plus every complete compressed row.
pub fn adapter_tiny_compressor_only(seed: u64) -> AdapterTiny {
    let mut inference = inference_config();
    inference["compress_ratios"] = serde_json::json!([0, 8, 0, 0]);
    adapter_tiny_from(seed, inference)
}

/// The compressor-only checkpoint whose layer-1 compressor tensors are stored
/// for `coefficient * head_dim` channels and a norm of `head_dim` (zero data):
/// a geometry the runtime refuses, used to prove it is refused.
pub fn adapter_tiny_compressor_geometry(
    seed: u64,
    coefficient: usize,
    head_dim: usize,
) -> AdapterTiny {
    let mut inference = inference_config();
    inference["compress_ratios"] = serde_json::json!([0, 8, 0, 0]);
    let args = ok(ModelArgs::from_json_str(&inference.to_string()));
    let mut tensors = synthetic::tiny_tensors(&args, seed);
    let width = coefficient * head_dim;
    for tensor in &mut tensors {
        let shape = match tensor.name.strip_prefix("layers.1.attn.compressor.") {
            Some("ape") => vec![8, width],
            Some("wkv.weight" | "wgate.weight") => vec![width, args.dim],
            Some("norm.weight") => vec![head_dim],
            _ => continue,
        };
        let element = if tensor.dtype == "BF16" { 2 } else { 4 };
        tensor.bytes = vec![0; shape.iter().product::<usize>() * element];
        tensor.shape = shape;
    }
    adapter_tiny_with(inference, args, tensors)
}

fn adapter_tiny_from(seed: u64, inference: serde_json::Value) -> AdapterTiny {
    let args = ok(ModelArgs::from_json_str(&inference.to_string()));
    let tensors = synthetic::tiny_tensors(&args, seed);
    adapter_tiny_with(inference, args, tensors)
}

pub(crate) fn adapter_tiny_with(
    inference: serde_json::Value,
    args: ModelArgs,
    tensors: Vec<atlas_oracle::safetensors::TensorSpec>,
) -> AdapterTiny {
    let dir = ok(tempfile::tempdir());
    ok(synthetic::write_checkpoint(
        dir.path(),
        &inference,
        &tensors,
        3,
    ));
    let oracle = ok(Checkpoint::open(dir.path()));
    let config: DeepSeekV4FlashConfig =
        ok(serde_json::from_value(hf_config(&inference, args.n_layers)));
    let manifest = dir.path().join("model.safetensors.index.json");
    AdapterTiny {
        dir,
        args,
        oracle,
        config,
        manifest,
    }
}

impl AdapterTiny {
    pub fn index(&self) -> CheckpointIndex {
        ok(CheckpointIndex::open(CheckpointSource::Manifest(
            self.manifest.clone(),
        )))
    }

    pub fn plan(&self, index: &CheckpointIndex) -> ModelPlan {
        ok(DeepSeekV4FlashAdapter.build_plan(&self.config, index))
    }
}

//! Tiny DeepSeek-V4.1 checkpoints that the engine opens through its adapter and
//! the reference opens directly.

use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_core::{ModelPlan, Operation, OperationKind, QuantizedInputPolicy};
use atlas_models::{
    ModelAdapter,
    deepseek_v41::{DeepSeekV41Adapter, DeepSeekV41Config as AdapterConfig},
};
use atlas_oracle::config::NumericsMode;
use atlas_oracle::deepseek_v41::{DeepSeekV41Config, DeepSeekV41Model};
use atlas_oracle::formats::f32_to_bf16_bits;
use atlas_oracle::safetensors::INDEX_FILE;
use serde_json::{Value, json};

use crate::deepseek_v41_fixture::official_config;
use crate::deepseek_v41_tiny_fixture::{
    tiny_config_json, tiny_shards, tiny_token_classes, write_shards,
};
use crate::ok;

/// The tiny model without its Engram layers. Its 160 values per stream make the
/// engine sum in more than one partial, so results differ from the reference in
/// the last bits.
pub fn wide_config() -> Value {
    let mut config = tiny_config_json();
    config["engram_layer_ids"] = json!([]);
    config["engram_num_embeddings"] = json!([]);
    config
}

/// The same layers in sizes for which the engine's 128-wide partial sums and
/// the reference's straight sums add the same numbers in the same order: all
/// four streams together have 128 values, an output group has 32.
pub fn exact_config() -> Value {
    let mut config = wide_config();
    for (field, value) in [
        ("dim", 32),
        ("moe_inter_dim", 64),
        ("n_heads", 2),
        ("head_dim", 32),
        ("rope_head_dim", 16),
        ("index_head_dim", 32),
    ] {
        config[field] = value.into();
    }
    config
}

/// `config` with the Engram layers of the tiny model, layers 1 and 4.
pub fn with_engram(mut config: Value) -> Value {
    let tiny = tiny_config_json();
    for field in ["engram_layer_ids", "engram_num_embeddings"] {
        config[field] = tiny[field].clone();
    }
    config
}

/// The released `config.json` form of a reference config.
fn released_config(config: &Value) -> Value {
    let mut released = official_config();
    released["image_token_id"] = json!(config["vocab_size"].as_u64().map(|size| size - 1));
    released["pad_token_id"] = config["engram_pad_id"].clone();
    let text = &mut released["text_config"];
    for (field, source) in [
        ("vocab_size", "vocab_size"),
        ("hidden_size", "dim"),
        ("moe_intermediate_size", "moe_inter_dim"),
        ("num_hidden_layers", "n_layers"),
        ("num_nextn_predict_layers", "n_mtp_layers"),
        ("num_attention_heads", "n_heads"),
        ("head_dim", "head_dim"),
        ("qk_rope_head_dim", "rope_head_dim"),
        ("q_lora_rank", "q_lora_rank"),
        ("o_lora_rank", "o_lora_rank"),
        ("o_groups", "o_groups"),
        ("swiglu_limit", "swiglu_limit"),
        ("rms_norm_eps", "norm_eps"),
        ("n_routed_experts", "n_routed_experts"),
        ("num_experts_per_tok", "n_activated_experts"),
        ("routed_scaling_factor", "route_scale"),
        ("sliding_window", "window_size"),
        ("compress_ratios", "compress_ratios"),
        ("kv_source_layer_ids", "kv_source_layers"),
        ("index_source_layer_ids", "index_source_layers"),
        ("index_n_heads", "index_n_heads"),
        ("index_head_dim", "index_head_dim"),
        ("index_topk", "index_topk"),
        ("candidate_source_layer_id", "candidate_source_layer"),
        ("candidate_topk_blocks", "candidate_topk_blocks"),
        ("candidate_block_size", "candidate_block_size"),
        ("hc_mult", "hc_mult"),
        ("hc_sinkhorn_iters", "hc_sinkhorn_iters"),
        ("hc_eps", "hc_eps"),
        ("engram_layer_ids", "engram_layer_ids"),
        ("engram_num_embeddings", "engram_num_embeddings"),
        ("engram_vocab_size", "engram_vocab_size"),
        ("engram_n_heads", "engram_n_heads"),
        ("engram_head_dim", "engram_head_dim"),
        ("engram_pad_token_id", "engram_pad_id"),
        (
            "engram_compressed_vocab_size",
            "engram_compressed_vocab_size",
        ),
    ] {
        text[field] = config[source].clone();
    }
    released
}

fn operation_layer(operation: &Operation) -> Option<u32> {
    match operation.kind() {
        OperationKind::Attention { layer }
        | OperationKind::Routing { layer }
        | OperationKind::SparseExperts { layer }
        | OperationKind::NgramEmbedding { layer }
        | OperationKind::StreamMix { layer, .. }
        | OperationKind::StreamCombine { layer, .. } => Some(*layer),
        _ => None,
    }
}

pub struct EngineTiny {
    directory: tempfile::TempDir,
    config: Value,
}

impl EngineTiny {
    pub fn new(config: Value) -> Self {
        Self::write(config, None)
    }

    /// A checkpoint whose token `n` embeds as `rows[n]`, with every layer as in
    /// `config`: feeding token `n` hands an operation exactly that input. The
    /// rows must hold BF16 values.
    pub fn with_embeddings(mut config: Value, rows: &[Vec<f32>]) -> Self {
        config["vocab_size"] = rows.len().into();
        let bytes = rows
            .iter()
            .flatten()
            .flat_map(|value| {
                let bits = f32_to_bf16_bits(*value);
                assert_eq!(
                    f32::from_bits(u32::from(bits) << 16).to_bits(),
                    value.to_bits()
                );
                bits.to_le_bytes()
            })
            .collect();
        Self::write(config, Some(bytes))
    }

    fn write(config: Value, embedding: Option<Vec<u8>>) -> Self {
        let directory = ok(tempfile::tempdir());
        let parsed = ok(DeepSeekV41Config::from_json(&config));
        let mut shards = tiny_shards(&parsed);
        if let Some(bytes) = embedding {
            for spec in shards.iter_mut().flatten() {
                if spec.name == "embed.weight" {
                    assert_eq!(spec.bytes.len(), bytes.len());
                    spec.bytes.clone_from(&bytes);
                }
            }
        }
        ok(write_shards(directory.path(), &config, &parsed, &shards));
        Self { directory, config }
    }

    pub fn root(&self) -> &std::path::Path {
        self.directory.path()
    }

    /// The reference's form of the config.
    pub(crate) const fn config(&self) -> &Value {
        &self.config
    }

    /// Replaces `config.json` by its released form, which the engine reads.
    pub fn write_released_config(&self) {
        let released = released_config(&self.config).to_string();
        ok(std::fs::write(self.root().join("config.json"), released));
    }

    pub fn index(&self) -> CheckpointIndex {
        ok(CheckpointIndex::open(CheckpointSource::Manifest(
            self.directory.path().join(INDEX_FILE),
        )))
    }

    /// The checkpoint cut after its first `layers` layers, for the engine and
    /// for the reference.
    pub fn first_layers(&self, layers: u32, mode: NumericsMode) -> (ModelPlan, DeepSeekV41Model) {
        let mut config = self.config.clone();
        config["n_layers"] = layers.into();
        for sources in ["kv_source_layers", "index_source_layers"] {
            if let Some(list) = config[sources].as_array_mut() {
                list.retain(|layer| layer.as_u64() < Some(layers.into()));
            }
        }
        let engram: Vec<bool> = match config["engram_layer_ids"].as_array() {
            Some(ids) => (ids.iter().map(|id| id.as_u64() < Some(layers.into()))).collect(),
            None => Vec::new(),
        };
        for field in ["engram_layer_ids", "engram_num_embeddings"] {
            if let Some(list) = config[field].as_array_mut() {
                let mut kept = engram.iter();
                list.retain(|_| kept.next() == Some(&true));
            }
        }
        if config["candidate_source_layer"].as_u64() >= Some(layers.into()) {
            config["candidate_source_layer"] = json!(-1);
        }
        let plan = self.plan(mode);
        let operations = plan
            .operations()
            .iter()
            .filter(|operation| operation_layer(operation).is_none_or(|layer| layer < layers))
            .cloned()
            .collect();
        let cut = ok(ModelPlan::new(
            "first-layers",
            plan.tensors().cloned().collect(),
            plan.weight_groups().cloned().collect(),
            operations,
        ))
        .with_residual_streams(plan.residual_streams())
        .with_quantized_input_policy(plan.quantized_input_policy());
        (cut, self.load(&config, mode))
    }

    /// The adapter's plan, with the reference's activation numerics for
    /// `UpstreamQat`.
    pub fn plan(&self, mode: NumericsMode) -> ModelPlan {
        self.plan_as(&self.config, mode)
    }

    /// The plan of the same tensors under an edited config.
    pub fn plan_as(&self, config: &Value, mode: NumericsMode) -> ModelPlan {
        let config: AdapterConfig = ok(serde_json::from_value(released_config(config)));
        let plan = ok(DeepSeekV41Adapter.build_plan(&config, &self.index()));
        match mode {
            NumericsMode::F32 => plan,
            NumericsMode::UpstreamQat => plan.with_quantized_input_policy(
                QuantizedInputPolicy::DynamicBlockFp8Ue8m0(ok(config.quantized_input_policy())),
            ),
        }
    }

    /// The class of every token, which the released model derives from its
    /// tokenizer.
    pub fn token_classes(&self) -> Vec<u32> {
        let config = ok(DeepSeekV41Config::from_json(&self.config));
        tiny_token_classes(config.vocab_size).class_of_token
    }

    pub fn oracle(&self, mode: NumericsMode) -> DeepSeekV41Model {
        self.load(&self.config, mode)
    }

    fn load(&self, config: &Value, mode: NumericsMode) -> DeepSeekV41Model {
        let config = ok(DeepSeekV41Config::from_json(config));
        let classes = tiny_token_classes(config.vocab_size);
        ok(DeepSeekV41Model::load(
            self.directory.path(),
            config,
            &classes,
            mode,
        ))
    }
}

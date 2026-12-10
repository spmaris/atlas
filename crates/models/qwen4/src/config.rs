use serde::Deserialize;

use atlas_model_api::ModelError;

const LINEAR_ATTENTION: &str = "linear_attention";
const INDEXED_ATTENTION: &str = "indexed_attention";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Qwen4LayerKind {
    LinearAttention,
    IndexedAttention,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(from = "RootConfig")]
pub struct Qwen4Config {
    pub(crate) text: TextConfig,
}

#[derive(Deserialize)]
struct RootConfig {
    text_config: TextConfig,
}

impl From<RootConfig> for Qwen4Config {
    fn from(root: RootConfig) -> Self {
        Self {
            text: root.text_config,
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
pub(crate) struct RopeParameters {
    pub(crate) rope_theta: f64,
    pub(crate) partial_rotary_factor: f64,
    #[serde(default = "default_rope_type")]
    pub(crate) rope_type: String,
}

fn default_rope_type() -> String {
    "default".to_owned()
}

#[derive(Clone, Debug, Deserialize)]
pub(crate) struct TextConfig {
    pub(crate) hidden_size: u32,
    pub(crate) num_hidden_layers: u32,
    pub(crate) layer_types: Vec<String>,
    pub(crate) vocab_size: u32,
    pub(crate) eos_token_id: u32,
    #[serde(default)]
    pub(crate) pad_token_id: Option<u32>,
    pub(crate) rms_norm_eps: f32,
    pub(crate) dtype: String,
    pub(crate) hidden_act: String,
    #[serde(default)]
    pub(crate) output_gate_type: Option<String>,
    #[serde(default)]
    pub(crate) tie_word_embeddings: bool,
    #[serde(default)]
    pub(crate) attention_bias: bool,
    pub(crate) num_attention_heads: u32,
    pub(crate) num_key_value_heads: u32,
    pub(crate) head_dim: u32,
    pub(crate) rope_parameters: RopeParameters,
    pub(crate) indexer_n_heads: u32,
    pub(crate) indexer_kv_heads: u32,
    pub(crate) indexer_head_dim: u32,
    pub(crate) indexer_budget: u32,
    pub(crate) indexer_compress_ratio: u32,
    #[serde(default)]
    pub(crate) max_position_embeddings: Option<u32>,
    pub(crate) linear_conv_kernel_dim: u32,
    pub(crate) linear_key_head_dim: u32,
    pub(crate) linear_num_key_heads: u32,
    pub(crate) linear_value_head_dim: u32,
    pub(crate) linear_num_value_heads: u32,
    pub(crate) num_experts: u32,
    pub(crate) num_experts_per_tok: u32,
    pub(crate) moe_intermediate_size: u32,
    pub(crate) shared_expert_intermediate_size: u32,
    pub(crate) norm_topk_prob: bool,
    pub(crate) hc_count: u32,
    pub(crate) hc_lowrank: u32,
    #[serde(default)]
    pub(crate) ple_layer_ids: Vec<u32>,
    pub(crate) ple_embed_dim: u32,
    pub(crate) ple_conv_kernel_size: u32,
    pub(crate) ngram_size: u32,
    pub(crate) heads_per_ngram: u32,
    pub(crate) ngram_vocab_size_base: u64,
    pub(crate) make_ngram_vocab_size_divisible_by: u64,
    pub(crate) split_ngram_parts: u32,
    pub(crate) seed: u64,
}

fn parse_layer_kind(kind: &str) -> Option<Qwen4LayerKind> {
    match kind {
        LINEAR_ATTENTION => Some(Qwen4LayerKind::LinearAttention),
        INDEXED_ATTENTION | "full_attention" => Some(Qwen4LayerKind::IndexedAttention),
        _ => None,
    }
}

impl Qwen4Config {
    /// The kind of `layer`, or `None` if it is out of range or unsupported.
    #[must_use]
    pub fn layer_kind(&self, layer: u32) -> Option<Qwen4LayerKind> {
        match self.text.layer_types.get(layer as usize) {
            Some(kind) => parse_layer_kind(kind),
            None => None,
        }
    }

    /// Refuses every setting the v1 runtime does not execute.
    pub fn validate(&self) -> Result<(), ModelError> {
        let text = &self.text;
        for (field, value) in [
            ("hidden_size", text.hidden_size),
            ("num_hidden_layers", text.num_hidden_layers),
            ("vocab_size", text.vocab_size),
            ("num_attention_heads", text.num_attention_heads),
            ("num_key_value_heads", text.num_key_value_heads),
            ("head_dim", text.head_dim),
            ("indexer_n_heads", text.indexer_n_heads),
            ("indexer_head_dim", text.indexer_head_dim),
            ("indexer_budget", text.indexer_budget),
            ("indexer_compress_ratio", text.indexer_compress_ratio),
            ("linear_conv_kernel_dim", text.linear_conv_kernel_dim),
            ("linear_key_head_dim", text.linear_key_head_dim),
            ("linear_num_key_heads", text.linear_num_key_heads),
            ("linear_value_head_dim", text.linear_value_head_dim),
            ("linear_num_value_heads", text.linear_num_value_heads),
            ("num_experts", text.num_experts),
            ("num_experts_per_tok", text.num_experts_per_tok),
            ("moe_intermediate_size", text.moe_intermediate_size),
            (
                "shared_expert_intermediate_size",
                text.shared_expert_intermediate_size,
            ),
            ("hc_count", text.hc_count),
            ("hc_lowrank", text.hc_lowrank),
        ] {
            if value == 0 {
                return Err(ModelError::InvalidZero { field });
            }
        }
        if text.dtype != "bfloat16" {
            return Err(ModelError::UnsupportedDType {
                field: "dtype",
                value: text.dtype.clone(),
            });
        }
        if text.layer_types.len() as u64 != u64::from(text.num_hidden_layers) {
            return Err(ModelError::InvalidLayerTypeCount {
                expected: u64::from(text.num_hidden_layers),
                actual: text.layer_types.len(),
            });
        }
        for (layer, kind) in text.layer_types.iter().enumerate() {
            if parse_layer_kind(kind).is_none() {
                return Err(ModelError::UnsupportedLayerType {
                    layer,
                    kind: kind.clone(),
                });
            }
        }
        if text.num_experts_per_tok > text.num_experts {
            return Err(ModelError::InvalidTopK {
                top_k: text.num_experts_per_tok,
                experts: text.num_experts,
            });
        }
        let rotary = f64::from(text.head_dim) * text.rope_parameters.partial_rotary_factor;
        for (holds, field, reason) in [
            (
                text.hidden_act == "silu",
                "hidden_act",
                "only silu is executable",
            ),
            (
                text.output_gate_type.as_deref() == Some("sigmoid"),
                "output_gate_type",
                "only the sigmoid output gate is executable",
            ),
            (
                text.norm_topk_prob,
                "norm_topk_prob",
                "the router renormalises the selected weights",
            ),
            (
                !text.tie_word_embeddings,
                "tie_word_embeddings",
                "the language-model head is a separate tensor",
            ),
            (
                !text.attention_bias,
                "attention_bias",
                "projections have no bias tensors",
            ),
            (
                text.rope_parameters.rope_type == "default",
                "rope_parameters.rope_type",
                "only default rotary embedding is executable",
            ),
            (text.hc_count > 1, "hc_count", "needs at least two streams"),
            (
                text.indexer_kv_heads == 1,
                "indexer_kv_heads",
                "the indexer has one key head",
            ),
            (
                text.eos_token_id < text.vocab_size
                    && text.pad_token_id.is_none_or(|id| id < text.vocab_size),
                "eos_token_id",
                "special token ids must lie inside the vocabulary",
            ),
            (
                rotary.fract() == 0.0 && rotary >= 2.0 && rotary.rem_euclid(2.0) == 0.0,
                "rope_parameters.partial_rotary_factor",
                "must give a positive even rotary width",
            ),
            (
                rotary <= f64::from(text.head_dim.min(text.indexer_head_dim)),
                "rope_parameters.partial_rotary_factor",
                "the rotary width must fit the attention and indexer heads",
            ),
        ] {
            if !holds {
                return Err(ModelError::InvalidConfigValue { field, reason });
            }
        }
        for (field, value, divisor) in [
            (
                "num_attention_heads",
                text.num_attention_heads,
                text.num_key_value_heads,
            ),
            (
                "linear_num_value_heads",
                text.linear_num_value_heads,
                text.linear_num_key_heads,
            ),
            (
                "indexer_budget",
                text.indexer_budget,
                text.indexer_compress_ratio,
            ),
        ] {
            if !value.is_multiple_of(divisor) {
                return Err(ModelError::InvalidDimensionDivisibility {
                    field,
                    value,
                    divisor,
                });
            }
        }
        self.validate_ngram()
    }

    fn validate_ngram(&self) -> Result<(), ModelError> {
        let text = &self.text;
        if text.ple_layer_ids.is_empty() {
            return Ok(());
        }
        for (field, value) in [
            ("ple_embed_dim", u64::from(text.ple_embed_dim)),
            ("ple_conv_kernel_size", u64::from(text.ple_conv_kernel_size)),
            ("heads_per_ngram", u64::from(text.heads_per_ngram)),
            ("split_ngram_parts", u64::from(text.split_ngram_parts)),
            (
                "make_ngram_vocab_size_divisible_by",
                text.make_ngram_vocab_size_divisible_by,
            ),
            ("ngram_vocab_size_base", text.ngram_vocab_size_base),
        ] {
            if value == 0 {
                return Err(ModelError::InvalidZero { field });
            }
        }
        if text.ngram_size < 2 {
            return Err(ModelError::InvalidConfigValue {
                field: "ngram_size",
                reason: "needs a context of at least one token",
            });
        }
        if text.ngram_vocab_size_base > u64::from(u32::MAX) {
            return Err(ModelError::InvalidConfigValue {
                field: "ngram_vocab_size_base",
                reason: "must fit 32 bits",
            });
        }
        let heads = (text.ngram_size - 1).saturating_mul(text.heads_per_ngram);
        if !text.ple_embed_dim.is_multiple_of(heads) {
            return Err(ModelError::InvalidDimensionDivisibility {
                field: "ple_embed_dim",
                value: text.ple_embed_dim,
                divisor: heads,
            });
        }
        let mut previous = 0;
        for id in &text.ple_layer_ids {
            if *id < 1 || *id > text.num_hidden_layers || *id <= previous {
                return Err(ModelError::InvalidConfigValue {
                    field: "ple_layer_ids",
                    reason: "must be strictly increasing one-indexed layers",
                });
            }
            if self.layer_kind(*id - 1) != Some(Qwen4LayerKind::LinearAttention) {
                return Err(ModelError::InvalidConfigValue {
                    field: "ple_layer_ids",
                    reason: "n-gram embedding is only supported on linear-attention layers",
                });
            }
            previous = *id;
        }
        Ok(())
    }
}

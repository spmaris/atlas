use serde::{Deserialize, de::IgnoredAny};

use atlas_core::{
    DynamicBlockFp8Ue8m0Policy, KvQuantizationSpan, NumericsPolicyError, OutputRounding,
};

mod gguf;
mod validate;

pub use gguf::{GgufConfiguration, gguf_token_classes};

/// `config.json` of a DeepSeek-V4.1 checkpoint. A field this file does not
/// name is a parse error, so a new setting can never be ignored silently.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeepSeekV41Config {
    architectures: Vec<String>,
    model_type: String,
    dtype: String,
    pad_token_id: u32,
    pub(crate) image_token_id: u32,
    quantization_config: QuantizationConfig,
    #[serde(rename = "text_config")]
    pub(crate) text: TextConfig,
    // Not part of a text plan: provenance, sequence tokens (the tokenizer owns
    // them) and the excluded vision tower.
    #[serde(default, rename = "transformers_version")]
    _transformers_version: IgnoredAny,
    #[serde(default, rename = "bos_token_id")]
    _bos_token_id: IgnoredAny,
    #[serde(default, rename = "eos_token_id")]
    _eos_token_id: IgnoredAny,
    #[serde(default, rename = "vision_config")]
    _vision_config: IgnoredAny,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct QuantizationConfig {
    quant_method: String,
    activation_scheme: String,
    weight_block_size: [u32; 2],
    scale_fmt: String,
    expert_dtype: String,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct RopeScalingConfig {
    rope_type: String,
    pub(crate) factor: f64,
    pub(crate) beta_fast: f64,
    pub(crate) beta_slow: f64,
    pub(crate) original_max_position_embeddings: u64,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct TextConfig {
    model_type: String,
    pub(crate) vocab_size: u32,
    pub(crate) hidden_size: u32,
    pub(crate) moe_intermediate_size: u32,
    pub(crate) num_hidden_layers: u32,
    pub(crate) num_attention_heads: u32,
    num_key_value_heads: u32,
    pub(crate) head_dim: u32,
    pub(crate) qk_rope_head_dim: u32,
    pub(crate) q_lora_rank: u32,
    pub(crate) o_lora_rank: u32,
    pub(crate) o_groups: u32,
    hidden_act: String,
    pub(crate) swiglu_limit: f32,
    pub(crate) rms_norm_eps: f32,
    attention_bias: bool,
    tie_word_embeddings: bool,
    max_position_embeddings: u64,
    pub(crate) rope_theta: f64,
    pub(crate) rope_scaling: RopeScalingConfig,
    pub(crate) n_routed_experts: u32,
    n_shared_experts: u32,
    pub(crate) num_experts_per_tok: u32,
    scoring_func: String,
    topk_method: String,
    norm_topk_prob: bool,
    pub(crate) routed_scaling_factor: f32,
    pub(crate) sliding_window: u32,
    compress_ratios: Vec<u32>,
    pub(crate) compress_rope_theta: f64,
    kv_source_layer_ids: Vec<u32>,
    index_source_layer_ids: Vec<u32>,
    pub(crate) index_n_heads: u32,
    pub(crate) index_head_dim: u32,
    pub(crate) index_topk: u32,
    // Signed: the reference switches pre-filtering off with a negative layer.
    candidate_source_layer_id: i64,
    pub(crate) candidate_topk_blocks: u32,
    pub(crate) candidate_block_size: u32,
    pub(crate) hc_mult: u32,
    pub(crate) hc_sinkhorn_iters: u32,
    pub(crate) hc_eps: f32,
    pub(crate) engram_layer_ids: Vec<u32>,
    pub(crate) engram_num_embeddings: Vec<u64>,
    pub(crate) engram_max_ngram_size: u32,
    pub(crate) engram_vocab_size: u32,
    pub(crate) engram_n_heads: u32,
    pub(crate) engram_head_dim: u32,
    pub(crate) engram_pad_token_id: u32,
    pub(crate) engram_compressed_vocab_size: u32,
    pub(crate) num_nextn_predict_layers: u32,
    // Training and cache switches without effect on the plan.
    #[serde(default, rename = "attention_dropout")]
    _attention_dropout: IgnoredAny,
    #[serde(default, rename = "initializer_range")]
    _initializer_range: IgnoredAny,
    #[serde(default, rename = "use_cache")]
    _use_cache: IgnoredAny,
    // The drafter is excluded from the plan together with its `mtp.` tensors.
    #[serde(default, rename = "dspark_block_size")]
    _dspark_block_size: IgnoredAny,
    #[serde(default, rename = "dspark_noise_token_id")]
    _dspark_noise_token_id: IgnoredAny,
    #[serde(default, rename = "dspark_target_layer_ids")]
    _dspark_target_layer_ids: IgnoredAny,
    #[serde(default, rename = "dspark_markov_rank")]
    _dspark_markov_rank: IgnoredAny,
    #[serde(default, rename = "dspark_n_routed_experts")]
    _dspark_n_routed_experts: IgnoredAny,
    #[serde(default, rename = "dspark_num_experts_per_tok")]
    _dspark_num_experts_per_tok: IgnoredAny,
}

impl TextConfig {
    /// `None` past the last layer; `validate` guarantees one ratio per layer.
    pub(crate) fn compression_ratio(&self, layer: u32) -> Option<u32> {
        self.compress_ratios.get(layer as usize).copied()
    }

    /// The layer whose compressed rows and index keys `layer` attends to.
    pub(crate) fn kv_source(&self, layer: u32) -> Option<u32> {
        last_at_or_before(&self.kv_source_layer_ids, layer)
    }

    /// The layer whose indexer chooses the compressed rows of `layer`.
    pub(crate) fn index_source(&self, layer: u32) -> Option<u32> {
        last_at_or_before(&self.index_source_layer_ids, layer)
    }

    pub(crate) fn candidate_source(&self) -> Option<u32> {
        u32::try_from(self.candidate_source_layer_id).ok()
    }
}

fn last_at_or_before(layers: &[u32], layer: u32) -> Option<u32> {
    layers
        .iter()
        .copied()
        .take_while(|source| *source <= layer)
        .last()
}

impl DeepSeekV41Config {
    #[must_use]
    pub const fn layers(&self) -> u32 {
        self.text.num_hidden_layers
    }

    #[must_use]
    pub const fn max_context(&self) -> u64 {
        self.text.max_position_embeddings
    }

    /// The numerics the reference always runs with: activations in the groups
    /// of the weight scale blocks, whole window rows, and the output-down
    /// input as well. As for every adapter the plan itself declares plain F32;
    /// the caller chooses.
    pub fn quantized_input_policy(
        &self,
    ) -> Result<DynamicBlockFp8Ue8m0Policy, NumericsPolicyError> {
        let block = self.quantization_config.weight_block_size[0];
        match DynamicBlockFp8Ue8m0Policy::new(block, block, OutputRounding::Bf16) {
            Ok(policy) => Ok(policy
                .with_kv_span(KvQuantizationSpan::WholeRow)
                .with_quantized_output_down_input()),
            Err(error) => Err(error),
        }
    }
}

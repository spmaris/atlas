mod gguf;

pub use gguf::GgufConfiguration;

use serde::Deserialize;

use atlas_model_api::{DeepSeekScoringFunction, ModelError};

#[derive(Clone, Debug, Deserialize)]
pub struct DeepSeekV4FlashConfig {
    #[serde(rename = "num_hidden_layers", alias = "n_layers")]
    layers: u32,
    #[serde(rename = "n_routed_experts", alias = "n_experts")]
    experts: u32,
    #[serde(rename = "num_experts_per_tok", alias = "n_activated_experts")]
    top_k: u32,
    #[serde(default, rename = "n_shared_experts")]
    shared_experts: Option<u32>,
    #[serde(alias = "dim")]
    hidden_size: u32,
    #[serde(rename = "vocab_size")]
    vocabulary_size: u32,
    #[serde(default, rename = "num_nextn_predict_layers")]
    nextn_predict_layers: u32,
    moe_intermediate_size: u32,
    #[serde(rename = "num_hash_layers")]
    hash_layers: u32,
    #[serde(rename = "num_attention_heads")]
    attention_heads: u32,
    head_dim: u32,
    q_lora_rank: u32,
    o_groups: u32,
    o_lora_rank: u32,
    compress_ratios: Vec<u32>,
    index_n_heads: u32,
    index_head_dim: u32,
    hc_mult: u32,
    expert_dtype: DeepSeekExpertDType,
    #[serde(default)]
    swiglu_limit: f32,
    #[serde(default)]
    quantization_config: Option<QuantizationConfig>,
    scoring_func: String,
    routed_scaling_factor: f32,
    norm_topk_prob: bool,
    rms_norm_eps: f32,
    hc_eps: f32,
    hc_sinkhorn_iters: u32,
    #[serde(rename = "qk_rope_head_dim")]
    rope_head_dim: u32,
    #[serde(rename = "sliding_window")]
    window: u32,
    index_topk: u32,
    rope_theta: f64,
    compress_rope_theta: f64,
    rope_scaling: RopeScalingConfig,
    /// The weights come from a GGUF file, whose tensor types replace the
    /// quantization configuration.
    #[serde(skip)]
    typed_by_tensors: bool,
}

#[derive(Clone, Debug, Deserialize)]
struct RopeScalingConfig {
    #[serde(rename = "type")]
    kind: String,
    factor: f64,
    original_max_position_embeddings: u64,
    beta_fast: f64,
    beta_slow: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeepSeekYarn {
    pub factor: f64,
    pub original_max_position_embeddings: u64,
    pub beta_fast: f64,
    pub beta_slow: f64,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum DeepSeekExpertDType {
    Fp4,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq)]
pub enum DeepSeekScaleFormat {
    #[serde(rename = "ue8m0")]
    Ue8m0,
}

#[derive(Clone, Debug, Deserialize)]
struct QuantizationConfig {
    weight_block_size: [u32; 2],
    scale_fmt: DeepSeekScaleFormat,
}

impl DeepSeekV4FlashConfig {
    #[must_use]
    pub const fn swiglu_limit(&self) -> f32 {
        self.swiglu_limit
    }
    pub fn validate(&self) -> Result<(), ModelError> {
        for (field, value) in [
            ("layers", self.layers),
            ("experts", self.experts),
            ("top_k", self.top_k),
            ("hidden_size", self.hidden_size),
            ("vocabulary_size", self.vocabulary_size),
            ("moe_intermediate_size", self.moe_intermediate_size),
            ("num_attention_heads", self.attention_heads),
            ("head_dim", self.head_dim),
            ("q_lora_rank", self.q_lora_rank),
            ("o_groups", self.o_groups),
            ("o_lora_rank", self.o_lora_rank),
            ("index_n_heads", self.index_n_heads),
            ("index_head_dim", self.index_head_dim),
            ("hc_mult", self.hc_mult),
            ("hc_sinkhorn_iters", self.hc_sinkhorn_iters),
            ("qk_rope_head_dim", self.rope_head_dim),
            ("sliding_window", self.window),
            ("index_topk", self.index_topk),
        ] {
            if value == 0 {
                return Err(ModelError::InvalidZero { field });
            }
        }
        if self.top_k > self.experts {
            return Err(ModelError::InvalidTopK {
                top_k: self.top_k,
                experts: self.experts,
            });
        }
        if self.shared_experts != Some(1) {
            return Err(ModelError::UnsupportedSharedExpertCount {
                count: self.shared_experts,
            });
        }
        let expected_compression_ratios =
            u64::from(self.layers) + u64::from(self.nextn_predict_layers);
        if self.compress_ratios.len() as u64 != expected_compression_ratios {
            return Err(ModelError::InvalidCompressionRatioCount {
                expected: expected_compression_ratios,
                actual: self.compress_ratios.len(),
            });
        }
        if self.hash_layers > self.layers {
            return Err(ModelError::InvalidHashLayerCount {
                hash_layers: self.hash_layers,
                layers: self.layers,
            });
        }
        for (field, value, divisor) in [
            ("num_attention_heads", self.attention_heads, self.o_groups),
            ("hidden_size", self.hidden_size, 2),
            ("moe_intermediate_size", self.moe_intermediate_size, 2),
        ] {
            if value % divisor != 0 {
                return Err(ModelError::InvalidDimensionDivisibility {
                    field,
                    value,
                    divisor,
                });
            }
        }
        match self.weight_block_size() {
            Some(block_size) if block_size[0] == 0 || block_size[1] == 0 => {
                return Err(ModelError::InvalidWeightBlock { block_size });
            }
            Some(_) | None => {}
        }
        if self.quantization_config.is_none() && !self.typed_by_tensors {
            return Err(ModelError::MissingExpertQuantizationConfig);
        }
        match self.validate_attention_and_streams() {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        self.validate_routing_and_numerics()
    }

    fn validate_attention_and_streams(&self) -> Result<(), ModelError> {
        for (layer, ratio) in self.compress_ratios.iter().enumerate() {
            if !matches!(*ratio, 0 | 4 | 8 | 128) {
                return Err(ModelError::UnsupportedCompressionRatio {
                    layer,
                    ratio: *ratio,
                });
            }
        }
        if self.hc_mult < 2 {
            return Err(ModelError::InvalidConfigValue {
                field: "hc_mult",
                reason: "hyper-connections need at least two residual streams",
            });
        }
        if !self.rope_head_dim.is_multiple_of(2) || self.rope_head_dim >= self.head_dim {
            return Err(ModelError::InvalidConfigValue {
                field: "qk_rope_head_dim",
                reason: "must be even and smaller than head_dim",
            });
        }
        for (field, value) in [
            ("rope_theta", self.rope_theta),
            ("compress_rope_theta", self.compress_rope_theta),
        ] {
            if !value.is_finite() || value <= 1.0 {
                return Err(ModelError::InvalidConfigValue {
                    field,
                    reason: "must be finite and greater than one",
                });
            }
        }
        if self.rope_scaling.kind != "yarn" {
            return Err(ModelError::UnsupportedRopeScaling {
                kind: self.rope_scaling.kind.clone(),
            });
        }
        let scaling = &self.rope_scaling;
        let positive = |value: f64| value.is_finite() && value > 0.0;
        if !positive(scaling.factor)
            || !positive(scaling.beta_fast)
            || !positive(scaling.beta_slow)
            || scaling.original_max_position_embeddings == 0
        {
            return Err(ModelError::InvalidConfigValue {
                field: "rope_scaling",
                reason: "factor, beta_fast, beta_slow and original_max_position_embeddings must be positive and finite",
            });
        }
        Ok(())
    }

    fn validate_routing_and_numerics(&self) -> Result<(), ModelError> {
        for (field, value) in [
            ("rms_norm_eps", self.rms_norm_eps),
            ("hc_eps", self.hc_eps),
            ("routed_scaling_factor", self.routed_scaling_factor),
        ] {
            if !value.is_finite() || value <= 0.0 {
                return Err(ModelError::InvalidConfigValue {
                    field,
                    reason: "must be finite and greater than zero",
                });
            }
        }
        let scoring_function = match self.scoring_function() {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        if self.norm_topk_prob != (scoring_function != DeepSeekScoringFunction::Softmax) {
            return Err(ModelError::NormTopkProbDisagreesWithReference {
                scoring_function,
                norm_topk_prob: self.norm_topk_prob,
            });
        }
        Ok(())
    }
    #[must_use]
    pub const fn layers(&self) -> u32 {
        self.layers
    }
    #[must_use]
    pub const fn experts(&self) -> u32 {
        self.experts
    }
    #[must_use]
    pub const fn top_k(&self) -> u32 {
        self.top_k
    }
    #[must_use]
    pub const fn shared_experts(&self) -> Option<u32> {
        self.shared_experts
    }
    #[must_use]
    pub const fn hidden_size(&self) -> u32 {
        self.hidden_size
    }
    #[must_use]
    pub const fn vocabulary_size(&self) -> u32 {
        self.vocabulary_size
    }
    #[must_use]
    pub const fn nextn_predict_layers(&self) -> u32 {
        self.nextn_predict_layers
    }
    #[must_use]
    pub const fn moe_intermediate_size(&self) -> u32 {
        self.moe_intermediate_size
    }
    #[must_use]
    pub const fn hash_layers(&self) -> u32 {
        self.hash_layers
    }
    #[must_use]
    pub const fn attention_heads(&self) -> u32 {
        self.attention_heads
    }
    #[must_use]
    pub const fn head_dim(&self) -> u32 {
        self.head_dim
    }
    #[must_use]
    pub const fn q_lora_rank(&self) -> u32 {
        self.q_lora_rank
    }
    #[must_use]
    pub const fn output_groups(&self) -> u32 {
        self.o_groups
    }
    #[must_use]
    pub const fn output_lora_rank(&self) -> u32 {
        self.o_lora_rank
    }
    #[must_use]
    pub fn compression_ratio(&self, layer: u32) -> Option<u32> {
        self.compress_ratios.get(layer as usize).copied()
    }
    #[must_use]
    pub const fn index_heads(&self) -> u32 {
        self.index_n_heads
    }
    #[must_use]
    pub const fn index_head_dim(&self) -> u32 {
        self.index_head_dim
    }
    #[must_use]
    pub const fn hyper_connection_multiplier(&self) -> u32 {
        self.hc_mult
    }
    #[must_use]
    pub const fn weight_block_size(&self) -> Option<[u32; 2]> {
        match &self.quantization_config {
            Some(config) => Some(config.weight_block_size),
            None => None,
        }
    }
    pub fn scoring_function(&self) -> Result<DeepSeekScoringFunction, ModelError> {
        match self.scoring_func.as_str() {
            "sqrtsoftplus" => Ok(DeepSeekScoringFunction::SqrtSoftplus),
            "softmax" => Ok(DeepSeekScoringFunction::Softmax),
            "sigmoid" => Ok(DeepSeekScoringFunction::Sigmoid),
            other => Err(ModelError::UnsupportedScoringFunction {
                value: other.to_owned(),
            }),
        }
    }
    #[must_use]
    pub const fn routed_scaling_factor(&self) -> f32 {
        self.routed_scaling_factor
    }
    #[must_use]
    pub const fn norm_topk_prob(&self) -> bool {
        self.norm_topk_prob
    }
    #[must_use]
    pub const fn rms_norm_eps(&self) -> f32 {
        self.rms_norm_eps
    }
    #[must_use]
    pub const fn hc_eps(&self) -> f32 {
        self.hc_eps
    }
    #[must_use]
    pub const fn hc_sinkhorn_iters(&self) -> u32 {
        self.hc_sinkhorn_iters
    }
    #[must_use]
    pub const fn rope_head_dim(&self) -> u32 {
        self.rope_head_dim
    }
    #[must_use]
    pub const fn sliding_window(&self) -> u32 {
        self.window
    }
    #[must_use]
    pub const fn index_topk(&self) -> u32 {
        self.index_topk
    }
    #[must_use]
    pub const fn rope_theta(&self) -> f64 {
        self.rope_theta
    }
    #[must_use]
    pub const fn compress_rope_theta(&self) -> f64 {
        self.compress_rope_theta
    }
    #[must_use]
    pub const fn yarn(&self) -> DeepSeekYarn {
        DeepSeekYarn {
            factor: self.rope_scaling.factor,
            original_max_position_embeddings: self.rope_scaling.original_max_position_embeddings,
            beta_fast: self.rope_scaling.beta_fast,
            beta_slow: self.rope_scaling.beta_slow,
        }
    }
    #[must_use]
    pub const fn expert_dtype(&self) -> DeepSeekExpertDType {
        self.expert_dtype
    }
    /// Whether tensor types, not a quantization configuration, say how the
    /// weights are stored, as in a GGUF file.
    #[must_use]
    pub const fn typed_by_tensors(&self) -> bool {
        self.typed_by_tensors
    }
    #[must_use]
    pub const fn scale_format(&self) -> Option<DeepSeekScaleFormat> {
        match &self.quantization_config {
            Some(config) => Some(config.scale_fmt),
            None => None,
        }
    }
}

use serde::Deserialize;

use crate::ModelError;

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
        if self.quantization_config.is_none() {
            return Err(ModelError::MissingExpertQuantizationConfig);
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
    #[must_use]
    pub const fn expert_dtype(&self) -> DeepSeekExpertDType {
        self.expert_dtype
    }
    #[must_use]
    pub const fn scale_format(&self) -> Option<DeepSeekScaleFormat> {
        match &self.quantization_config {
            Some(config) => Some(config.scale_fmt),
            None => None,
        }
    }
}

use std::collections::BTreeSet;

use atlas_checkpoint::Gguf;
use atlas_model_api::{GgufSettings, GgufSettingsError, ModelError};

use super::{DeepSeekExpertDType, DeepSeekV4FlashConfig, RopeScalingConfig};
use crate::gguf::{ARCHITECTURE, EMBEDDING};

/// ggml's number for the square-root-softplus expert scoring.
const GATING_SQRT_SOFTPLUS: u32 = 4;
const GATING_SOFTMAX: u32 = 1;
const GATING_SIGMOID: u32 = 2;

/// A configuration read from a GGUF file.
#[derive(Debug)]
pub struct GgufConfiguration {
    pub config: DeepSeekV4FlashConfig,
    /// Metadata keys the file lacks and config.json supplied.
    pub supplied_by_config: BTreeSet<String>,
}

impl DeepSeekV4FlashConfig {
    /// Takes the configuration from GGUF metadata. `beside` is the model's
    /// config.json, needed only if the metadata is incomplete: it supplies the
    /// missing values and must agree with the present ones.
    ///
    /// Draft layers are left out: the runtime does not execute them, and most
    /// GGUF files do not contain them.
    pub fn from_gguf(
        gguf: &Gguf,
        beside: Option<&DeepSeekV4FlashConfig>,
    ) -> Result<GgufConfiguration, ModelError> {
        let mut settings = match GgufSettings::new(gguf.metadata(), ARCHITECTURE) {
            Ok(value) => value,
            Err(error) => return Err(error.into()),
        };
        let vocabulary_size = match vocabulary(gguf) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let read = match read_settings(&mut settings, vocabulary_size, beside) {
            Ok(value) => value,
            Err(error) => return Err(error.into()),
        };
        match read {
            Some(config) => Ok(GgufConfiguration {
                config,
                supplied_by_config: settings.missing().clone(),
            }),
            None => Err(settings.unresolved().into()),
        }
    }
}

fn vocabulary(gguf: &Gguf) -> Result<u32, ModelError> {
    let tensor = match gguf.tensor(EMBEDDING) {
        Some(value) => value,
        None => {
            return Err(ModelError::MissingTensor {
                name: EMBEDDING.to_owned(),
            });
        }
    };
    match tensor.shape() {
        [rows, _] => u32::try_from(*rows).ok(),
        _ => None,
    }
    .ok_or_else(|| {
        GgufSettingsError::TensorShape {
            tensor: EMBEDDING.to_owned(),
            shape: tensor.shape().to_vec(),
            expected: "expected one row per vocabulary entry",
        }
        .into()
    })
}

/// `None` if neither the metadata nor config.json has some value; the settings
/// then know which.
fn read_settings(
    s: &mut GgufSettings<'_>,
    vocabulary_size: u32,
    beside: Option<&DeepSeekV4FlashConfig>,
) -> Result<Option<DeepSeekV4FlashConfig>, GgufSettingsError> {
    macro_rules! take {
        ($read:expr) => {
            match $read {
                Ok(value) => value,
                Err(error) => return Err(error),
            }
        };
    }
    let c = beside;
    let draft_layers = take!(s.count_or_zero("nextn_predict_layers"));
    // The block count includes the draft layers the file declares.
    let blocks = take!(s.count(
        "block_count",
        c.map(|c| c.layers.saturating_add(draft_layers))
    ));
    let layers = match blocks {
        None => None,
        Some(blocks) => match blocks.checked_sub(draft_layers) {
            Some(value) => Some(value),
            None => {
                return Err(GgufSettingsError::Value {
                    key: format!("{ARCHITECTURE}.nextn_predict_layers"),
                    value: draft_layers.to_string(),
                    expected: "expected at most block_count draft layers",
                });
            }
        },
    };
    let experts = take!(s.count("expert_count", c.map(|c| c.experts)));
    let top_k = take!(s.count("expert_used_count", c.map(|c| c.top_k)));
    let shared_experts = take!(s.count("expert_shared_count", c.and_then(|c| c.shared_experts)));
    let hidden_size = take!(s.count("embedding_length", c.map(|c| c.hidden_size)));
    let moe_intermediate_size = take!(s.count(
        "expert_feed_forward_length",
        c.map(|c| c.moe_intermediate_size)
    ));
    let hash_layers = take!(s.count("hash_layer_count", c.map(|c| c.hash_layers)));
    let attention_heads = take!(s.count("attention.head_count", c.map(|c| c.attention_heads)));
    let head_dim = take!(s.count("attention.key_length", c.map(|c| c.head_dim)));
    let q_lora_rank = take!(s.count("attention.q_lora_rank", c.map(|c| c.q_lora_rank)));
    let o_groups = take!(s.count("attention.output_group_count", c.map(|c| c.o_groups)));
    let o_lora_rank = take!(s.count("attention.output_lora_rank", c.map(|c| c.o_lora_rank)));
    let compress_ratios = take!(s.layer_counts(
        "attention.compress_ratios",
        layers.map_or(usize::MAX, |layers| layers as usize),
        c.map(|c| c.compress_ratios.clone())
    ));
    let index_n_heads = take!(s.count("attention.indexer.head_count", c.map(|c| c.index_n_heads)));
    let index_head_dim =
        take!(s.count("attention.indexer.key_length", c.map(|c| c.index_head_dim)));
    let index_topk = take!(s.count("attention.indexer.top_k", c.map(|c| c.index_topk)));
    let hc_mult = take!(s.count("hyper_connection.count", c.map(|c| c.hc_mult)));
    let hc_sinkhorn_iters = take!(s.count(
        "hyper_connection.sinkhorn_iterations",
        c.map(|c| c.hc_sinkhorn_iters)
    ));
    let hc_eps = take!(s.number("hyper_connection.epsilon", c.map(|c| c.hc_eps)));
    let swiglu_limit = take!(s.uniform_number("swiglu_clamp_exp", c.map(|c| c.swiglu_limit)));
    // The shared expert is planned with the routed experts' limit; a file without
    // its own value means the same.
    if s.has("swiglu_clamp_shexp") {
        take!(s.uniform_number("swiglu_clamp_shexp", swiglu_limit));
    }
    let gating = take!(s.count(
        "expert_gating_func",
        c.and_then(|c| gating(&c.scoring_func))
    ));
    let routed_scaling_factor =
        take!(s.number("expert_weights_scale", c.map(|c| c.routed_scaling_factor)));
    let norm_topk_prob = take!(s.flag("expert_weights_norm", c.map(|c| c.norm_topk_prob)));
    let rms_norm_eps = take!(s.number(
        "attention.layer_norm_rms_epsilon",
        c.map(|c| c.rms_norm_eps)
    ));
    let rope_head_dim = take!(s.count("rope.dimension_count", c.map(|c| c.rope_head_dim)));
    let window = take!(s.count("attention.sliding_window", c.map(|c| c.window)));
    let rope_theta = take!(s.number("rope.freq_base", c.map(|c| c.rope_theta as f32)));
    let compress_rope_theta = take!(s.number(
        "attention.compress_rope_freq_base",
        c.map(|c| c.compress_rope_theta as f32),
    ));
    let rope = c.map(|c| &c.rope_scaling);
    let kind = take!(s.text("rope.scaling.type", rope.map(|r| r.kind.clone())));
    let factor = take!(s.number("rope.scaling.factor", rope.map(|r| r.factor as f32)));
    let original = take!(s.count(
        "rope.scaling.original_context_length",
        rope.and_then(|r| u32::try_from(r.original_max_position_embeddings).ok()),
    ));
    let beta_fast = take!(s.number(
        "rope.scaling.yarn_beta_fast",
        rope.map(|r| r.beta_fast as f32)
    ));
    let beta_slow = take!(s.number(
        "rope.scaling.yarn_beta_slow",
        rope.map(|r| r.beta_slow as f32)
    ));
    let scoring_func = match gating {
        None => None,
        Some(GATING_SQRT_SOFTPLUS) => Some("sqrtsoftplus"),
        Some(GATING_SOFTMAX) => Some("softmax"),
        Some(GATING_SIGMOID) => Some("sigmoid"),
        Some(other) => {
            return Err(GgufSettingsError::Value {
                key: format!("{ARCHITECTURE}.expert_gating_func"),
                value: other.to_string(),
                expected: "expected 1 (softmax), 2 (sigmoid) or 4 (sqrtsoftplus)",
            });
        }
    };
    let build = || {
        Some(DeepSeekV4FlashConfig {
            layers: layers?,
            experts: experts?,
            top_k: top_k?,
            shared_experts: Some(shared_experts?),
            hidden_size: hidden_size?,
            vocabulary_size,
            nextn_predict_layers: 0,
            moe_intermediate_size: moe_intermediate_size?,
            hash_layers: hash_layers?,
            attention_heads: attention_heads?,
            head_dim: head_dim?,
            q_lora_rank: q_lora_rank?,
            o_groups: o_groups?,
            o_lora_rank: o_lora_rank?,
            compress_ratios: compress_ratios?,
            index_n_heads: index_n_heads?,
            index_head_dim: index_head_dim?,
            hc_mult: hc_mult?,
            expert_dtype: DeepSeekExpertDType::Fp4,
            swiglu_limit: swiglu_limit?,
            quantization_config: None,
            scoring_func: scoring_func?.to_owned(),
            routed_scaling_factor: routed_scaling_factor?,
            norm_topk_prob: norm_topk_prob?,
            rms_norm_eps: rms_norm_eps?,
            hc_eps: hc_eps?,
            hc_sinkhorn_iters: hc_sinkhorn_iters?,
            rope_head_dim: rope_head_dim?,
            window: window?,
            index_topk: index_topk?,
            rope_theta: f64::from(rope_theta?),
            compress_rope_theta: f64::from(compress_rope_theta?),
            rope_scaling: RopeScalingConfig {
                kind: kind?,
                factor: f64::from(factor?),
                original_max_position_embeddings: u64::from(original?),
                beta_fast: f64::from(beta_fast?),
                beta_slow: f64::from(beta_slow?),
            },
            typed_by_tensors: true,
        })
    };
    Ok(build())
}

fn gating(scoring_func: &str) -> Option<u32> {
    match scoring_func {
        "sqrtsoftplus" => Some(GATING_SQRT_SOFTPLUS),
        "softmax" => Some(GATING_SOFTMAX),
        "sigmoid" => Some(GATING_SIGMOID),
        _ => None,
    }
}

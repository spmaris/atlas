use atlas_core::Fp8BlockEdge;
use atlas_model_api::ModelError;

use super::{DeepSeekV41Config, TextConfig};
use crate::engram::bucket_ranges;

/// Refuses every value but `expected`.
fn exactly(
    field: &'static str,
    value: impl ToString,
    expected: &'static str,
) -> Result<(), ModelError> {
    let value = value.to_string();
    if value == expected {
        Ok(())
    } else {
        Err(ModelError::UnsupportedConfigValue {
            field,
            value,
            expected,
        })
    }
}

fn invalid(field: &'static str, reason: &'static str) -> ModelError {
    ModelError::InvalidConfigValue { field, reason }
}

fn all(checks: impl IntoIterator<Item = Result<(), ModelError>>) -> Result<(), ModelError> {
    for check in checks {
        match check {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

/// Whether `layers` is strictly ascending and stays below `limit`.
fn ascending_below(layers: &[u32], limit: u32) -> bool {
    layers.windows(2).all(|pair| pair[0] < pair[1])
        && layers.last().is_none_or(|last| *last < limit)
}

impl DeepSeekV41Config {
    /// Checks every assumption the plan makes about the model.
    pub fn validate(&self) -> Result<(), ModelError> {
        let quantization = &self.quantization_config;
        let text = &self.text;
        match all([
            exactly(
                "architectures",
                self.architectures.join(","),
                "DeepseekV41ForCausalLM",
            ),
            exactly("model_type", &self.model_type, "deepseek_v41"),
            exactly("dtype", &self.dtype, "bfloat16"),
            exactly("quant_method", &quantization.quant_method, "fp8"),
            exactly(
                "activation_scheme",
                &quantization.activation_scheme,
                "dynamic",
            ),
            exactly(
                "weight_block_size",
                format!("{:?}", quantization.weight_block_size),
                "[32, 32]",
            ),
            exactly("scale_fmt", &quantization.scale_fmt, "ue8m0"),
            exactly("expert_dtype", &quantization.expert_dtype, "fp4"),
        ]) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        // In this order: later checks rely on nonzero dimensions.
        for check in [
            TextConfig::validate_fixed_values,
            TextConfig::validate_dimensions,
            TextConfig::validate_scalars,
            TextConfig::validate_layer_roles,
            TextConfig::validate_engram,
        ] {
            match check(text) {
                Ok(()) => {}
                Err(error) => return Err(error),
            }
        }
        if self.image_token_id >= text.vocab_size {
            return Err(invalid("image_token_id", "must be inside the vocabulary"));
        }
        if self.pad_token_id != text.engram_pad_token_id {
            return Err(invalid("engram_pad_token_id", "must equal pad_token_id"));
        }
        Ok(())
    }
}

impl TextConfig {
    fn validate_fixed_values(&self) -> Result<(), ModelError> {
        all([
            exactly(
                "text_config.model_type",
                &self.model_type,
                "deepseek_v41_text",
            ),
            exactly("num_key_value_heads", self.num_key_value_heads, "1"),
            exactly("hidden_act", &self.hidden_act, "silu"),
            exactly("attention_bias", self.attention_bias, "false"),
            exactly("tie_word_embeddings", self.tie_word_embeddings, "false"),
            exactly("rope_type", &self.rope_scaling.rope_type, "yarn"),
            exactly("n_shared_experts", self.n_shared_experts, "1"),
            exactly("scoring_func", &self.scoring_func, "sqrtsoftplus"),
            exactly("topk_method", &self.topk_method, "noaux_tc"),
            exactly("norm_topk_prob", self.norm_topk_prob, "true"),
        ])
    }

    fn validate_dimensions(&self) -> Result<(), ModelError> {
        for (field, value) in [
            ("vocab_size", self.vocab_size),
            ("hidden_size", self.hidden_size),
            ("moe_intermediate_size", self.moe_intermediate_size),
            ("num_hidden_layers", self.num_hidden_layers),
            ("num_attention_heads", self.num_attention_heads),
            ("head_dim", self.head_dim),
            ("qk_rope_head_dim", self.qk_rope_head_dim),
            ("q_lora_rank", self.q_lora_rank),
            ("o_lora_rank", self.o_lora_rank),
            ("o_groups", self.o_groups),
            ("n_routed_experts", self.n_routed_experts),
            ("num_experts_per_tok", self.num_experts_per_tok),
            ("sliding_window", self.sliding_window),
            ("index_n_heads", self.index_n_heads),
            ("index_head_dim", self.index_head_dim),
            ("index_topk", self.index_topk),
            ("candidate_topk_blocks", self.candidate_topk_blocks),
            ("candidate_block_size", self.candidate_block_size),
            ("hc_sinkhorn_iters", self.hc_sinkhorn_iters),
            ("engram_n_heads", self.engram_n_heads),
            ("engram_head_dim", self.engram_head_dim),
            ("engram_vocab_size", self.engram_vocab_size),
            (
                "engram_compressed_vocab_size",
                self.engram_compressed_vocab_size,
            ),
        ] {
            if value == 0 {
                return Err(ModelError::InvalidZero { field });
            }
        }
        if self.max_position_embeddings == 0 {
            return Err(ModelError::InvalidZero {
                field: "max_position_embeddings",
            });
        }
        if self.num_experts_per_tok > self.n_routed_experts {
            return Err(ModelError::InvalidTopK {
                top_k: self.num_experts_per_tok,
                experts: self.n_routed_experts,
            });
        }
        // Weights and activations are quantized in blocks and groups of 32, and
        // no width the model uses leaves a partial one.
        let block = Fp8BlockEdge::Edge32.get();
        for (field, value, divisor) in [
            ("hidden_size", self.hidden_size, block),
            ("moe_intermediate_size", self.moe_intermediate_size, block),
            ("head_dim", self.head_dim, block),
            ("q_lora_rank", self.q_lora_rank, block),
            ("o_lora_rank", self.o_lora_rank, block),
            ("index_head_dim", self.index_head_dim, block),
            ("engram_head_dim", self.engram_head_dim, block),
            (
                "num_attention_heads",
                self.num_attention_heads,
                self.o_groups,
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
        if !self.qk_rope_head_dim.is_multiple_of(2)
            || self.qk_rope_head_dim >= self.head_dim
            || self.qk_rope_head_dim > self.index_head_dim
        {
            return Err(invalid(
                "qk_rope_head_dim",
                "must be even, smaller than head_dim and at most index_head_dim",
            ));
        }
        if self.hc_mult < 2 {
            return Err(invalid(
                "hc_mult",
                "hyper-connections need at least two residual streams",
            ));
        }
        Ok(())
    }

    fn validate_scalars(&self) -> Result<(), ModelError> {
        for (field, value) in [
            ("swiglu_limit", self.swiglu_limit),
            ("rms_norm_eps", self.rms_norm_eps),
            ("routed_scaling_factor", self.routed_scaling_factor),
            ("hc_eps", self.hc_eps),
        ] {
            if !value.is_finite() || value <= 0.0 {
                return Err(invalid(field, "must be finite and greater than zero"));
            }
        }
        for (field, value) in [
            ("rope_theta", self.rope_theta),
            ("compress_rope_theta", self.compress_rope_theta),
        ] {
            if !value.is_finite() || value <= 1.0 {
                return Err(invalid(field, "must be finite and greater than one"));
            }
        }
        let scaling = &self.rope_scaling;
        if [scaling.factor, scaling.beta_fast, scaling.beta_slow]
            .iter()
            .any(|value| !value.is_finite() || *value <= 0.0)
            || scaling.original_max_position_embeddings == 0
        {
            return Err(invalid(
                "rope_scaling",
                "factor, beta_fast, beta_slow and original_max_position_embeddings must be positive and finite",
            ));
        }
        Ok(())
    }

    /// Compression ratios and the layers that own compressed rows, selections
    /// and candidates.
    fn validate_layer_roles(&self) -> Result<(), ModelError> {
        let layers = self.num_hidden_layers;
        let expected = u64::from(layers) + u64::from(self.num_nextn_predict_layers);
        if self.compress_ratios.len() as u64 != expected {
            return Err(ModelError::InvalidCompressionRatioCount {
                expected,
                actual: self.compress_ratios.len(),
            });
        }
        let (trunk, draft) = self.compress_ratios.split_at(layers as usize);
        if draft.iter().any(|ratio| *ratio != 0) {
            return Err(invalid(
                "compress_ratios",
                "draft layers must attend over the window only",
            ));
        }
        for (field, sources) in [
            ("kv_source_layer_ids", &self.kv_source_layer_ids),
            ("index_source_layer_ids", &self.index_source_layer_ids),
        ] {
            if !ascending_below(sources, layers) {
                return Err(invalid(field, "must be ascending transformer layers"));
            }
            if sources.iter().any(|layer| trunk[*layer as usize] == 0) {
                return Err(invalid(field, "must name layers that compress"));
            }
        }
        if self
            .kv_source_layer_ids
            .iter()
            .any(|layer| !self.index_source_layer_ids.contains(layer))
        {
            return Err(invalid(
                "index_source_layer_ids",
                "must include every compressed key/value source, which makes the index keys",
            ));
        }
        for (layer, ratio) in (0_u32..).zip(trunk) {
            match *ratio {
                0 => continue,
                1 | 2 => {}
                ratio => {
                    return Err(ModelError::UnsupportedConfigValue {
                        field: "compress_ratios",
                        value: ratio.to_string(),
                        expected: "0, 1 or 2",
                    });
                }
            }
            match self.kv_source(layer) {
                Some(source) if trunk[source as usize] == *ratio => {}
                _ => {
                    return Err(invalid(
                        "kv_source_layer_ids",
                        "every compressing layer needs a source with its own ratio at or before it",
                    ));
                }
            }
        }
        self.validate_candidates()
    }

    fn validate_candidates(&self) -> Result<(), ModelError> {
        let field = "candidate_source_layer_id";
        let source = match self.candidate_source() {
            Some(source) if self.index_source_layer_ids.contains(&source) => source,
            _ => return Err(invalid(field, "must be one of index_source_layer_ids")),
        };
        // The candidate mask numbers the compressed rows of one source.
        let restricted = self
            .index_source_layer_ids
            .iter()
            .filter(|layer| **layer > source);
        for layer in restricted {
            if self.kv_source(*layer) != self.kv_source(source) {
                return Err(invalid(
                    field,
                    "every later index source must select from the same compressed rows",
                ));
            }
        }
        Ok(())
    }

    fn validate_engram(&self) -> Result<(), ModelError> {
        if !ascending_below(&self.engram_layer_ids, self.num_hidden_layers) {
            return Err(invalid(
                "engram_layer_ids",
                "must be ascending transformer layers",
            ));
        }
        if self.engram_num_embeddings.len() != self.engram_layer_ids.len() {
            return Err(invalid(
                "engram_num_embeddings",
                "must hold one table size per Engram layer",
            ));
        }
        if self.engram_max_ngram_size < 2 {
            return Err(invalid("engram_max_ngram_size", "must be at least two"));
        }
        if self.engram_compressed_vocab_size > self.vocab_size {
            return Err(invalid(
                "engram_compressed_vocab_size",
                "must not exceed the vocabulary",
            ));
        }
        if self.engram_pad_token_id >= self.vocab_size {
            return Err(invalid(
                "engram_pad_token_id",
                "must be inside the vocabulary",
            ));
        }
        match bucket_ranges(self) {
            Ok(_) => Ok(()),
            Err(error) => Err(error),
        }
    }
}

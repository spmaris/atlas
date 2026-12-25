use std::collections::BTreeSet;

use atlas_checkpoint::{Gguf, GgufValue};
use atlas_model_api::{GgufSettings, GgufSettingsError, ModelError, gguf_vocabulary_size};
use serde::de::IgnoredAny;

use super::{DeepSeekV41Config, QuantizationConfig, RopeScalingConfig, TextConfig};
use crate::{
    engram::{bucket_ranges, hash_multipliers},
    gguf::{ARCHITECTURE, EMBEDDING},
};

/// ggml's number for the square-root-softplus expert scoring.
const GATING_SQRT_SOFTPLUS: u32 = 4;
const TOKENS: &str = "tokenizer.ggml.tokens";
/// The token that stands for image input, which the metadata does not name.
const IMAGE_TOKEN: &str = "<\u{ff5c}deepseek_image\u{ff5c}>";

/// A configuration read from a GGUF file.
#[derive(Debug)]
pub struct GgufConfiguration {
    pub config: DeepSeekV41Config,
    /// Metadata keys the file lacks and config.json supplied.
    pub supplied_by_config: BTreeSet<String>,
}

macro_rules! take {
    ($read:expr) => {
        match $read {
            Ok(value) => value,
            Err(error) => return Err(error.into()),
        }
    };
}

impl DeepSeekV41Config {
    /// Takes the configuration from GGUF metadata. `beside` is the model's
    /// config.json, needed only if the metadata is incomplete: it supplies the
    /// missing values and must agree with the present ones.
    ///
    /// The drafter is left out: the runtime does not execute it, and most GGUF
    /// files do not contain it. Hash constants that the file carries must be
    /// those the plan derives, because the tables were filled with them.
    pub fn from_gguf(
        gguf: &Gguf,
        beside: Option<&DeepSeekV41Config>,
    ) -> Result<GgufConfiguration, ModelError> {
        let mut settings = take!(GgufSettings::new(gguf.metadata(), ARCHITECTURE));
        let text = take!(read_text(&mut settings, gguf, beside.map(|c| &c.text)));
        let image_token_id = image_token(gguf).or(beside.map(|c| c.image_token_id));
        let (text, image_token_id) = match (text, image_token_id) {
            (Some(text), Some(image)) => (text, image),
            (_, image) => {
                if image.is_none() {
                    settings.note_missing(TOKENS);
                }
                return Err(settings.unresolved().into());
            }
        };
        let config = DeepSeekV41Config {
            architectures: vec!["DeepseekV41ForCausalLM".to_owned()],
            model_type: "deepseek_v41".to_owned(),
            dtype: "bfloat16".to_owned(),
            pad_token_id: text.engram_pad_token_id,
            image_token_id,
            // The converter drops this section. It is fixed for the family and
            // names the blocks of the quantisers, not the types in the file.
            quantization_config: QuantizationConfig {
                quant_method: "fp8".to_owned(),
                activation_scheme: "dynamic".to_owned(),
                weight_block_size: [32, 32],
                scale_fmt: "ue8m0".to_owned(),
                expert_dtype: "fp4".to_owned(),
            },
            text,
            _transformers_version: IgnoredAny,
            _bos_token_id: IgnoredAny,
            _eos_token_id: IgnoredAny,
            _vision_config: IgnoredAny,
        };
        match config.validate() {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        match check_hash_constants(gguf, &config.text) {
            Ok(()) => Ok(GgufConfiguration {
                config,
                supplied_by_config: settings.missing().clone(),
            }),
            Err(error) => Err(error),
        }
    }
}

/// The class of every token that the file's tables are hashed over, if it says.
pub fn gguf_token_classes(gguf: &Gguf) -> Result<Option<Vec<u32>>, GgufSettingsError> {
    let key = format!("{ARCHITECTURE}.engram.token_map");
    integers(gguf, &key, |value| u32::try_from(value).ok())
}

/// The list under the full `key`, each element turned by `convert`.
fn integers<T>(
    gguf: &Gguf,
    key: &str,
    convert: impl Fn(u64) -> Option<T>,
) -> Result<Option<Vec<T>>, GgufSettingsError> {
    let Some(stored) = gguf.metadata().get(key) else {
        return Ok(None);
    };
    let values = stored.as_array().and_then(|values| {
        values
            .iter()
            .map(|value| GgufValue::as_u64(value).and_then(&convert))
            .collect()
    });
    match values {
        Some(values) => Ok(Some(values)),
        None => Err(GgufSettingsError::Value {
            key: key.to_owned(),
            value: "of another type or range".to_owned(),
            expected: "expected an array of integers",
        }),
    }
}

fn image_token(gguf: &Gguf) -> Option<u32> {
    let tokens = gguf.metadata().get(TOKENS)?.as_array()?;
    let at = tokens
        .iter()
        .position(|token| token.as_text() == Some(IMAGE_TOKEN))?;
    u32::try_from(at).ok()
}

/// Compares the multipliers, the bucket ranges and their offsets with those the
/// plan uses.
fn check_hash_constants(gguf: &Gguf, text: &TextConfig) -> Result<(), ModelError> {
    let ranges = take!(bucket_ranges(text)).concat();
    let mut offsets = Vec::with_capacity(ranges.len());
    let mut offset = 0_u64;
    for range in &ranges {
        offsets.push(offset);
        offset += range;
    }
    let mut multipliers = Vec::new();
    for layer in &text.engram_layer_ids {
        let layer = take!(hash_multipliers(text, *layer));
        multipliers.extend(
            layer
                .into_iter()
                .filter_map(|value| u64::try_from(value).ok()),
        );
    }
    for (name, derived) in [
        ("ple.head_vocab_sizes", ranges),
        ("ple.head_offsets", offsets),
        ("ple.layer_multipliers", multipliers),
    ] {
        let key = format!("{ARCHITECTURE}.{name}");
        match take!(integers(gguf, &key, Some)) {
            Some(stored) if stored != derived => {
                return Err(GgufSettingsError::Value {
                    key,
                    value: format!("{stored:?}"),
                    expected: "expected the hash constants that follow from the Engram settings",
                }
                .into());
            }
            Some(_) | None => {}
        }
    }
    Ok(())
}

/// The rows of each Engram layer's table, from the sizes of its bucket ranges.
fn table_rows(
    s: &mut GgufSettings<'_>,
    layers: Option<usize>,
    config: Option<&TextConfig>,
) -> Result<Option<Vec<u64>>, ModelError> {
    let flat = match config {
        Some(config) => {
            let ranges = take!(bucket_ranges(config)).concat();
            ranges
                .into_iter()
                .map(|size| u32::try_from(size).ok())
                .collect()
        }
        None => None,
    };
    let sizes: Option<Vec<u32>> = take!(s.counts("ple.head_vocab_sizes", flat));
    Ok(match (sizes, layers) {
        (Some(_), Some(0)) => Some(Vec::new()),
        (Some(sizes), Some(layers)) => Some(
            sizes
                .chunks(sizes.len().div_ceil(layers).max(1))
                .map(|sizes| sizes.iter().map(|size| u64::from(*size)).sum())
                .collect(),
        ),
        _ => None,
    })
}

/// `None` if neither the metadata nor config.json has some value; the settings
/// then know which.
fn read_text(
    s: &mut GgufSettings<'_>,
    gguf: &Gguf,
    c: Option<&TextConfig>,
) -> Result<Option<TextConfig>, ModelError> {
    let vocab_size = take!(gguf_vocabulary_size(gguf, EMBEDDING));
    let layers = take!(s.count("block_count", c.map(|c| c.num_hidden_layers)));
    let hidden_size = take!(s.count("embedding_length", c.map(|c| c.hidden_size)));
    let context = take!(s.count(
        "context_length",
        c.and_then(|c| u32::try_from(c.max_position_embeddings).ok())
    ));
    let experts = take!(s.count("expert_count", c.map(|c| c.n_routed_experts)));
    let top_k = take!(s.count("expert_used_count", c.map(|c| c.num_experts_per_tok)));
    let shared_experts = take!(s.count("expert_shared_count", c.map(|c| c.n_shared_experts)));
    let intermediate = take!(s.count(
        "expert_feed_forward_length",
        c.map(|c| c.moe_intermediate_size)
    ));
    let heads = take!(s.count("attention.head_count", c.map(|c| c.num_attention_heads)));
    let key_value_heads =
        take!(s.count("attention.head_count_kv", c.map(|c| c.num_key_value_heads)));
    let head_dim = take!(s.count("attention.key_length", c.map(|c| c.head_dim)));
    // Keys and values are one row here, so another width means another model.
    if s.has("attention.value_length") {
        take!(s.count("attention.value_length", head_dim));
    }
    let q_lora_rank = take!(s.count("attention.q_lora_rank", c.map(|c| c.q_lora_rank)));
    let o_groups = take!(s.count("attention.output_group_count", c.map(|c| c.o_groups)));
    let o_lora_rank = take!(s.count("attention.output_lora_rank", c.map(|c| c.o_lora_rank)));
    // The file appends the ratios of the drafter, which is not planned.
    let compress_ratios = take!(s.layer_counts(
        "attention.compress_ratios",
        layers.map_or(usize::MAX, |layers| layers as usize),
        c.map(|c| c.compress_ratios.clone())
    ));
    let kv_sources = take!(s.counts(
        "attention.kv_source_layers",
        c.map(|c| c.kv_source_layer_ids.clone())
    ));
    let index_sources = take!(s.counts(
        "attention.indexer.source_layers",
        c.map(|c| c.index_source_layer_ids.clone())
    ));
    let index_n_heads = take!(s.count("attention.indexer.head_count", c.map(|c| c.index_n_heads)));
    let index_head_dim =
        take!(s.count("attention.indexer.key_length", c.map(|c| c.index_head_dim)));
    let index_topk = take!(s.count("attention.indexer.top_k", c.map(|c| c.index_topk)));
    let candidate_source = take!(s.count(
        "attention.indexer.candidate_source_layer",
        c.and_then(TextConfig::candidate_source)
    ));
    let candidate_blocks = take!(s.count(
        "attention.indexer.candidate_top_k_blocks",
        c.map(|c| c.candidate_topk_blocks)
    ));
    let candidate_block_size = take!(s.count(
        "attention.indexer.candidate_block_size",
        c.map(|c| c.candidate_block_size)
    ));
    let hc_mult = take!(s.count("hyper_connection.count", c.map(|c| c.hc_mult)));
    let hc_sinkhorn_iters = take!(s.count(
        "hyper_connection.sinkhorn_iterations",
        c.map(|c| c.hc_sinkhorn_iters)
    ));
    let hc_eps = take!(s.number("hyper_connection.epsilon", c.map(|c| c.hc_eps)));
    let swiglu_limit = take!(s.uniform_number("swiglu_clamp_exp", c.map(|c| c.swiglu_limit)));
    // The shared expert is planned with the routed experts' limit.
    if s.has("swiglu_clamp_shexp") {
        take!(s.uniform_number("swiglu_clamp_shexp", swiglu_limit));
    }
    // `validate` has checked the scoring of a config.json.
    let gating = take!(s.count("expert_gating_func", c.map(|_| GATING_SQRT_SOFTPLUS)));
    let scoring_func = match gating {
        Some(GATING_SQRT_SOFTPLUS) => Some("sqrtsoftplus".to_owned()),
        Some(other) => {
            return Err(GgufSettingsError::Value {
                key: format!("{ARCHITECTURE}.expert_gating_func"),
                value: other.to_string(),
                expected: "expected 4 (sqrtsoftplus)",
            }
            .into());
        }
        None => None,
    };
    let route_scale = take!(s.number("expert_weights_scale", c.map(|c| c.routed_scaling_factor)));
    let norm_topk_prob = take!(s.flag("expert_weights_norm", c.map(|c| c.norm_topk_prob)));
    let rms_norm_eps = take!(s.number(
        "attention.layer_norm_rms_epsilon",
        c.map(|c| c.rms_norm_eps)
    ));
    let rope_dims = take!(s.count("rope.dimension_count", c.map(|c| c.qk_rope_head_dim)));
    let window = take!(s.count("attention.sliding_window", c.map(|c| c.sliding_window)));
    let rope_theta = take!(s.number("rope.freq_base", c.map(|c| c.rope_theta as f32)));
    let compress_theta = take!(s.number(
        "attention.compress_rope_freq_base",
        c.map(|c| c.compress_rope_theta as f32)
    ));
    let rope = c.map(|c| &c.rope_scaling);
    let rope_type = take!(s.text("rope.scaling.type", rope.map(|r| r.rope_type.clone())));
    let factor = take!(s.number("rope.scaling.factor", rope.map(|r| r.factor as f32)));
    let original = take!(s.count(
        "rope.scaling.original_context_length",
        rope.and_then(|r| u32::try_from(r.original_max_position_embeddings).ok())
    ));
    let beta_fast = take!(s.number(
        "rope.scaling.yarn_beta_fast",
        rope.map(|r| r.beta_fast as f32)
    ));
    let beta_slow = take!(s.number(
        "rope.scaling.yarn_beta_slow",
        rope.map(|r| r.beta_slow as f32)
    ));
    let engram_layers = take!(s.counts("ple.layers", c.map(|c| c.engram_layer_ids.clone())));
    let ngram_size = take!(s.count("ple.ngram_size", c.map(|c| c.engram_max_ngram_size)));
    let ngram_heads = take!(s.count("ple.heads_per_ngram", c.map(|c| c.engram_n_heads)));
    let row_width = take!(s.count(
        "embedding_length_per_layer_input",
        c.map(|c| c.engram_head_dim)
    ));
    let rows = take!(table_rows(s, engram_layers.as_ref().map(Vec::len), c));
    let engram_vocab = take!(s.count("engram.vocab_size", c.map(|c| c.engram_vocab_size)));
    let pad = take!(s.count("engram.pad_token_id", c.map(|c| c.engram_pad_token_id)));
    let classes = take!(s.count(
        "engram.compressed_vocab_size",
        c.map(|c| c.engram_compressed_vocab_size)
    ));
    let build = || {
        Some(TextConfig {
            model_type: "deepseek_v41_text".to_owned(),
            vocab_size,
            hidden_size: hidden_size?,
            moe_intermediate_size: intermediate?,
            num_hidden_layers: layers?,
            num_attention_heads: heads?,
            num_key_value_heads: key_value_heads?,
            head_dim: head_dim?,
            qk_rope_head_dim: rope_dims?,
            q_lora_rank: q_lora_rank?,
            o_lora_rank: o_lora_rank?,
            o_groups: o_groups?,
            hidden_act: "silu".to_owned(),
            swiglu_limit: swiglu_limit?,
            rms_norm_eps: rms_norm_eps?,
            attention_bias: false,
            tie_word_embeddings: false,
            max_position_embeddings: u64::from(context?),
            rope_theta: f64::from(rope_theta?),
            rope_scaling: RopeScalingConfig {
                rope_type: rope_type?,
                factor: f64::from(factor?),
                beta_fast: f64::from(beta_fast?),
                beta_slow: f64::from(beta_slow?),
                original_max_position_embeddings: u64::from(original?),
            },
            n_routed_experts: experts?,
            n_shared_experts: shared_experts?,
            num_experts_per_tok: top_k?,
            scoring_func: scoring_func?,
            topk_method: "noaux_tc".to_owned(),
            norm_topk_prob: norm_topk_prob?,
            routed_scaling_factor: route_scale?,
            sliding_window: window?,
            compress_ratios: compress_ratios?,
            compress_rope_theta: f64::from(compress_theta?),
            kv_source_layer_ids: kv_sources?,
            index_source_layer_ids: index_sources?,
            index_n_heads: index_n_heads?,
            index_head_dim: index_head_dim?,
            index_topk: index_topk?,
            candidate_source_layer_id: i64::from(candidate_source?),
            candidate_topk_blocks: candidate_blocks?,
            candidate_block_size: candidate_block_size?,
            hc_mult: hc_mult?,
            hc_sinkhorn_iters: hc_sinkhorn_iters?,
            hc_eps: hc_eps?,
            engram_layer_ids: engram_layers?,
            engram_num_embeddings: rows?,
            engram_max_ngram_size: ngram_size?,
            engram_vocab_size: engram_vocab?,
            engram_n_heads: ngram_heads?,
            engram_head_dim: row_width?,
            engram_pad_token_id: pad?,
            engram_compressed_vocab_size: classes?,
            num_nextn_predict_layers: 0,
            _attention_dropout: IgnoredAny,
            _initializer_range: IgnoredAny,
            _use_cache: IgnoredAny,
            _dspark_block_size: IgnoredAny,
            _dspark_noise_token_id: IgnoredAny,
            _dspark_target_layer_ids: IgnoredAny,
            _dspark_markov_rank: IgnoredAny,
            _dspark_n_routed_experts: IgnoredAny,
            _dspark_num_experts_per_tok: IgnoredAny,
        })
    };
    Ok(build())
}

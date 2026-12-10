//! `text_config` of the Qwen4 `config.json`, with the derived sizes the
//! forward needs. Only the semantics this oracle implements are accepted.
use serde_json::Value;

use crate::error::OracleError;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    LinearAttention,
    /// `full_attention` and `indexed_attention`.
    FullAttention,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4Config {
    pub vocab_size: usize,
    pub hidden: usize,
    pub hc_count: usize,
    pub hc_lowrank: usize,
    pub eps: f32,
    pub layers: Vec<LayerKind>,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rope_theta: f32,
    pub rotary_dim: usize,
    pub gdn_key_heads: usize,
    pub gdn_value_heads: usize,
    pub gdn_key_dim: usize,
    pub gdn_value_dim: usize,
    pub gdn_conv_kernel: usize,
    pub experts: usize,
    pub experts_per_token: usize,
    pub norm_topk: bool,
    pub moe_inter: usize,
    pub shared_inter: usize,
    pub ple_layers: Vec<usize>,
    pub ple_embed_dim: usize,
    pub ple_conv_kernel: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub ngram_vocab_base: u64,
    pub ngram_shards: usize,
    pub seed: u64,
    pub eos: u32,
    pub max_context: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndexerConfig {
    pub heads: usize,
    pub head_dim: usize,
    pub ratio: usize,
    /// Tokens (not groups) selected per query.
    pub budget: usize,
}

impl IndexerConfig {
    pub fn from_json(text: &str) -> Result<Self, OracleError> {
        let root: Value =
            serde_json::from_str(text).map_err(|_| OracleError::Json { context: "config" })?;
        let t = field(&root, "text_config")?;
        let config = Self {
            heads: size(t, "indexer_n_heads")?,
            head_dim: size(t, "indexer_head_dim")?,
            ratio: size(t, "indexer_compress_ratio")?,
            budget: size(t, "indexer_budget")?,
        };
        if config.ratio == 0 || config.heads == 0 || config.group_budget() == 0 {
            return Err(bad(
                "indexer_budget",
                "needs at least one group of a nonzero ratio",
            ));
        }
        if size(t, "indexer_kv_heads")? != 1 {
            return Err(bad(
                "indexer_kv_heads",
                "only one indexer key head is implemented",
            ));
        }
        Ok(config)
    }

    pub fn group_budget(&self) -> usize {
        self.budget.checked_div(self.ratio).unwrap_or(0)
    }
}

fn field<'a>(v: &'a Value, name: &'static str) -> Result<&'a Value, OracleError> {
    v.get(name).ok_or(OracleError::InvalidConfig {
        field: name,
        reason: "missing",
    })
}

fn uint(v: &Value, name: &'static str) -> Result<u64, OracleError> {
    field(v, name)?.as_u64().ok_or(OracleError::InvalidConfig {
        field: name,
        reason: "not an unsigned integer",
    })
}

fn size(v: &Value, name: &'static str) -> Result<usize, OracleError> {
    Ok(uint(v, name)? as usize)
}

fn float(v: &Value, name: &'static str) -> Result<f64, OracleError> {
    field(v, name)?.as_f64().ok_or(OracleError::InvalidConfig {
        field: name,
        reason: "not a number",
    })
}

fn bad(field: &'static str, reason: &'static str) -> OracleError {
    OracleError::InvalidConfig { field, reason }
}

impl Qwen4Config {
    /// Parses the whole `config.json` text (the `text_config` object).
    pub fn from_json(text: &str) -> Result<Self, OracleError> {
        let root: Value =
            serde_json::from_str(text).map_err(|_| OracleError::Json { context: "config" })?;
        let t = field(&root, "text_config")?;
        if field(t, "hidden_act")?.as_str() != Some("silu") {
            return Err(bad("hidden_act", "only silu is implemented"));
        }
        if field(t, "output_gate_type")?.as_str() != Some("sigmoid") {
            return Err(bad("output_gate_type", "only sigmoid is implemented"));
        }
        let mut layers = Vec::new();
        for kind in field(t, "layer_types")?
            .as_array()
            .ok_or(bad("layer_types", "not an array"))?
        {
            layers.push(match kind.as_str() {
                Some("linear_attention") => LayerKind::LinearAttention,
                Some("full_attention" | "indexed_attention") => LayerKind::FullAttention,
                _ => return Err(bad("layer_types", "unknown layer type")),
            });
        }
        if layers.len() != size(t, "num_hidden_layers")? {
            return Err(bad("layer_types", "length differs from num_hidden_layers"));
        }
        let rope = field(t, "rope_parameters")?;
        let head_dim = size(t, "head_dim")?;
        let rotary = float(rope, "partial_rotary_factor")? * head_dim as f64;
        let mut ple_layers = Vec::new();
        for id in field(t, "ple_layer_ids")?
            .as_array()
            .ok_or(bad("ple_layer_ids", "not an array"))?
        {
            // One-indexed in the config, zero-indexed here.
            match id.as_u64() {
                Some(id) if id >= 1 => ple_layers.push(id as usize - 1),
                _ => return Err(bad("ple_layer_ids", "entries are one-indexed integers")),
            }
        }
        let eos = match field(t, "eos_token_id")? {
            Value::Array(ids) => ids.first().and_then(Value::as_u64),
            other => other.as_u64(),
        }
        .ok_or(bad("eos_token_id", "not an integer"))?;
        let config = Self {
            vocab_size: size(t, "vocab_size")?,
            hidden: size(t, "hidden_size")?,
            hc_count: size(t, "hc_count")?,
            hc_lowrank: size(t, "hc_lowrank")?,
            eps: float(t, "rms_norm_eps")? as f32,
            layers,
            heads: size(t, "num_attention_heads")?,
            kv_heads: size(t, "num_key_value_heads")?,
            head_dim,
            rope_theta: float(rope, "rope_theta")? as f32,
            rotary_dim: rotary as usize,
            gdn_key_heads: size(t, "linear_num_key_heads")?,
            gdn_value_heads: size(t, "linear_num_value_heads")?,
            gdn_key_dim: size(t, "linear_key_head_dim")?,
            gdn_value_dim: size(t, "linear_value_head_dim")?,
            gdn_conv_kernel: size(t, "linear_conv_kernel_dim")?,
            experts: size(t, "num_experts")?,
            experts_per_token: size(t, "num_experts_per_tok")?,
            norm_topk: field(t, "norm_topk_prob")?
                .as_bool()
                .ok_or(bad("norm_topk_prob", "not a bool"))?,
            moe_inter: size(t, "moe_intermediate_size")?,
            shared_inter: size(t, "shared_expert_intermediate_size")?,
            ple_layers,
            ple_embed_dim: size(t, "ple_embed_dim")?,
            ple_conv_kernel: size(t, "ple_conv_kernel_size")?,
            ngram_size: size(t, "ngram_size")?,
            heads_per_ngram: size(t, "heads_per_ngram")?,
            ngram_vocab_base: uint(t, "ngram_vocab_size_base")?,
            ngram_shards: size(t, "split_ngram_parts")?,
            seed: uint(t, "seed")?,
            eos: eos as u32,
            max_context: match t.get("max_position_embeddings") {
                Some(_) => size(t, "max_position_embeddings")?,
                None => usize::MAX,
            },
        };
        config.validate()?;
        Ok(config)
    }

    fn validate(&self) -> Result<(), OracleError> {
        if !self.rotary_dim.is_multiple_of(2) || self.rotary_dim > self.head_dim {
            return Err(bad("partial_rotary_factor", "rotary width must be even"));
        }
        if !self.heads.is_multiple_of(self.kv_heads)
            || !self.gdn_value_heads.is_multiple_of(self.gdn_key_heads)
        {
            return Err(bad("num_key_value_heads", "heads must group evenly"));
        }
        if self.ngram_size < 2 || self.ngram_size > 3 {
            return Err(bad("ngram_size", "only 2 or 3 is implemented"));
        }
        if !self.ple_embed_dim.is_multiple_of(self.ngram_heads()) || self.hc_count == 0 {
            return Err(bad(
                "ple_embed_dim",
                "must split evenly over the n-gram heads",
            ));
        }
        if self.experts_per_token == 0 || self.experts_per_token > self.experts {
            return Err(bad("num_experts_per_tok", "out of range"));
        }
        Ok(())
    }

    /// Total n-gram hash heads: `(ngram_size - 1) * heads_per_ngram`.
    pub fn ngram_heads(&self) -> usize {
        (self.ngram_size - 1) * self.heads_per_ngram
    }

    /// Width of one n-gram embedding row (128).
    pub fn ple_row_width(&self) -> usize {
        self.ple_embed_dim / self.ngram_heads()
    }

    /// Width of the hyper-connection stream bundle (8192).
    pub fn stream_width(&self) -> usize {
        self.hc_count * self.hidden
    }

    /// Width of the GDN `q|k|v` conv input (8192).
    pub fn gdn_conv_dim(&self) -> usize {
        2 * self.gdn_key_heads * self.gdn_key_dim + self.gdn_value_heads * self.gdn_value_dim
    }
}

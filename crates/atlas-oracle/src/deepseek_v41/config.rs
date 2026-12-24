//! The fields of the official `inference/config.json` that shape the text model.
use serde_json::Value;

use crate::error::OracleError;

/// Block edge shared by FP8 weights, FP4 weight scales and quantised
/// activations (`fp8_block_size`, `fp4_block_size`).
pub const QUANT_BLOCK: usize = 32;

#[derive(Debug, Clone)]
pub struct DeepSeekV41Config {
    pub vocab_size: usize,
    pub dim: usize,
    pub moe_inter_dim: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_routed_experts: usize,
    pub n_activated_experts: usize,
    pub route_scale: f32,
    pub swiglu_limit: f32,
    pub q_lora_rank: usize,
    pub head_dim: usize,
    pub rope_head_dim: usize,
    pub norm_eps: f32,
    pub o_groups: usize,
    pub o_lora_rank: usize,
    pub window_size: usize,
    pub compress_ratios: Vec<usize>,
    pub kv_source_layers: Vec<usize>,
    pub index_source_layers: Vec<usize>,
    pub original_seq_len: usize,
    pub rope_theta: f64,
    pub compress_rope_theta: f64,
    pub rope_factor: f64,
    pub beta_fast: f64,
    pub beta_slow: f64,
    pub index_n_heads: usize,
    pub index_head_dim: usize,
    pub index_topk: usize,
    pub candidates: Option<CandidateConfig>,
    pub hc_mult: usize,
    pub hc_sinkhorn_iters: usize,
    pub hc_eps: f32,
    pub engram: Option<EngramConfig>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CandidateConfig {
    pub source_layer: usize,
    pub topk_blocks: usize,
    pub block_size: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngramConfig {
    pub layer_ids: Vec<usize>,
    pub num_embeddings: Vec<usize>,
    pub max_ngram_size: usize,
    pub vocab_size: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub pad_id: usize,
    pub compressed_vocab_size: usize,
}

impl EngramConfig {
    /// Table rows read per token: 2-grams up to the largest, one per head.
    pub fn rows_per_token(&self) -> usize {
        (self.max_ngram_size - 1) * self.n_heads
    }
}

pub(super) fn invalid(field: &'static str, reason: &'static str) -> OracleError {
    OracleError::InvalidConfig { field, reason }
}

fn integers<const N: usize>(
    json: &Value,
    fields: [&'static str; N],
) -> Result<[usize; N], OracleError> {
    let mut values = [0_usize; N];
    for (slot, field) in values.iter_mut().zip(fields) {
        *slot = match json.get(field).and_then(Value::as_u64) {
            Some(value) => value as usize,
            None => return Err(invalid(field, "missing or not an unsigned integer")),
        };
    }
    Ok(values)
}

fn floats<const N: usize>(
    json: &Value,
    fields: [&'static str; N],
) -> Result<[f64; N], OracleError> {
    let mut values = [0.0_f64; N];
    for (slot, field) in values.iter_mut().zip(fields) {
        *slot = match json.get(field).and_then(Value::as_f64) {
            Some(value) => value,
            None => return Err(invalid(field, "missing or not a number")),
        };
    }
    Ok(values)
}

fn lists<const N: usize>(
    json: &Value,
    fields: [&'static str; N],
) -> Result<[Vec<usize>; N], OracleError> {
    let mut values = [const { Vec::new() }; N];
    for (slot, field) in values.iter_mut().zip(fields) {
        let items = match json.get(field).and_then(Value::as_array) {
            Some(items) => items,
            None => return Err(invalid(field, "missing or not a list")),
        };
        for item in items {
            match item.as_u64() {
                Some(item) => slot.push(item as usize),
                None => return Err(invalid(field, "holds something else than integers")),
            }
        }
    }
    Ok(values)
}

fn require_text(json: &Value, field: &'static str, wanted: &str) -> Result<(), OracleError> {
    match json.get(field).and_then(Value::as_str) {
        Some(value) if value == wanted => Ok(()),
        _ => Err(invalid(field, "has a value this reference does not cover")),
    }
}

fn parse_candidates(json: &Value) -> Result<Option<CandidateConfig>, OracleError> {
    // A negative source layer turns the candidate step off.
    match json.get("candidate_source_layer").and_then(Value::as_i64) {
        Some(source) if source >= 0 => {}
        _ => return Ok(None),
    }
    match integers(
        json,
        [
            "candidate_source_layer",
            "candidate_topk_blocks",
            "candidate_block_size",
        ],
    ) {
        Ok([source_layer, topk_blocks, block_size]) => Ok(Some(CandidateConfig {
            source_layer,
            topk_blocks,
            block_size,
        })),
        Err(error) => Err(error),
    }
}

fn parse_engram(json: &Value) -> Result<Option<EngramConfig>, OracleError> {
    let [layer_ids, num_embeddings] =
        match lists(json, ["engram_layer_ids", "engram_num_embeddings"]) {
            Ok(values) => values,
            Err(error) => return Err(error),
        };
    if layer_ids.is_empty() {
        return Ok(None);
    }
    match integers(
        json,
        [
            "engram_max_ngram_size",
            "engram_vocab_size",
            "engram_n_heads",
            "engram_head_dim",
            "engram_pad_id",
            "engram_compressed_vocab_size",
        ],
    ) {
        Ok(
            [
                max_ngram_size,
                vocab_size,
                n_heads,
                head_dim,
                pad_id,
                compressed_vocab_size,
            ],
        ) => Ok(Some(EngramConfig {
            layer_ids,
            num_embeddings,
            max_ngram_size,
            vocab_size,
            n_heads,
            head_dim,
            pad_id,
            compressed_vocab_size,
        })),
        Err(error) => Err(error),
    }
}

impl DeepSeekV41Config {
    pub fn from_json_str(text: &str) -> Result<Self, OracleError> {
        let json: Value = match serde_json::from_str(text) {
            Ok(json) => json,
            Err(_) => {
                return Err(OracleError::Json {
                    context: "model config",
                });
            }
        };
        Self::from_json(&json)
    }

    pub fn from_json(json: &Value) -> Result<Self, OracleError> {
        for (field, wanted) in [
            ("score_func", "sqrtsoftplus"),
            ("dtype", "fp8"),
            ("expert_dtype", "fp4"),
        ] {
            match require_text(json, field, wanted) {
                Ok(()) => {}
                Err(error) => return Err(error),
            }
        }
        let [vocab_size, dim, moe_inter_dim, n_layers, n_heads] = match integers(
            json,
            ["vocab_size", "dim", "moe_inter_dim", "n_layers", "n_heads"],
        ) {
            Ok(values) => values,
            Err(error) => return Err(error),
        };
        let [n_routed_experts, n_activated_experts, n_shared_experts] = match integers(
            json,
            [
                "n_routed_experts",
                "n_activated_experts",
                "n_shared_experts",
            ],
        ) {
            Ok(values) => values,
            Err(error) => return Err(error),
        };
        if n_shared_experts != 1 {
            return Err(invalid("n_shared_experts", "the reference asserts 1"));
        }
        let [
            q_lora_rank,
            head_dim,
            rope_head_dim,
            o_groups,
            o_lora_rank,
            window_size,
        ] = match integers(
            json,
            [
                "q_lora_rank",
                "head_dim",
                "rope_head_dim",
                "o_groups",
                "o_lora_rank",
                "window_size",
            ],
        ) {
            Ok(values) => values,
            Err(error) => return Err(error),
        };
        let [
            index_n_heads,
            index_head_dim,
            index_topk,
            original_seq_len,
            hc_mult,
            hc_sinkhorn_iters,
        ] = match integers(
            json,
            [
                "index_n_heads",
                "index_head_dim",
                "index_topk",
                "original_seq_len",
                "hc_mult",
                "hc_sinkhorn_iters",
            ],
        ) {
            Ok(values) => values,
            Err(error) => return Err(error),
        };
        let [route_scale, swiglu_limit, norm_eps, hc_eps] =
            match floats(json, ["route_scale", "swiglu_limit", "norm_eps", "hc_eps"]) {
                Ok(values) => values,
                Err(error) => return Err(error),
            };
        let [
            rope_theta,
            compress_rope_theta,
            rope_factor,
            beta_fast,
            beta_slow,
        ] = match floats(
            json,
            [
                "rope_theta",
                "compress_rope_theta",
                "rope_factor",
                "beta_fast",
                "beta_slow",
            ],
        ) {
            Ok(values) => values,
            Err(error) => return Err(error),
        };
        let [compress_ratios, kv_source_layers, index_source_layers] = match lists(
            json,
            ["compress_ratios", "kv_source_layers", "index_source_layers"],
        ) {
            Ok(values) => values,
            Err(error) => return Err(error),
        };
        let candidates = match parse_candidates(json) {
            Ok(candidates) => candidates,
            Err(error) => return Err(error),
        };
        let engram = match parse_engram(json) {
            Ok(engram) => engram,
            Err(error) => return Err(error),
        };
        let config = Self {
            vocab_size,
            dim,
            moe_inter_dim,
            n_layers,
            n_heads,
            n_routed_experts,
            n_activated_experts,
            route_scale: route_scale as f32,
            swiglu_limit: swiglu_limit as f32,
            q_lora_rank,
            head_dim,
            rope_head_dim,
            norm_eps: norm_eps as f32,
            o_groups,
            o_lora_rank,
            window_size,
            compress_ratios,
            kv_source_layers,
            index_source_layers,
            original_seq_len,
            rope_theta,
            compress_rope_theta,
            rope_factor,
            beta_fast,
            beta_slow,
            index_n_heads,
            index_head_dim,
            index_topk,
            candidates,
            hc_mult,
            hc_sinkhorn_iters,
            hc_eps: hc_eps as f32,
            engram,
        };
        match config.check_shapes() {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        match config.layer_roles() {
            Ok(_) => Ok(config),
            Err(error) => Err(error),
        }
    }

    /// Every quantised width is a multiple of the block (the reference
    /// asserts it), and counts that divide or cut are in range.
    fn check_shapes(&self) -> Result<(), OracleError> {
        let checks = [
            ("dim", self.dim, QUANT_BLOCK),
            ("moe_inter_dim", self.moe_inter_dim, QUANT_BLOCK),
            ("q_lora_rank", self.q_lora_rank, QUANT_BLOCK),
            ("head_dim", self.head_dim, QUANT_BLOCK),
            ("index_head_dim", self.index_head_dim, QUANT_BLOCK),
            ("o_lora_rank", self.o_groups * self.o_lora_rank, QUANT_BLOCK),
            ("n_heads", self.n_heads, self.o_groups),
            ("rope_head_dim", self.rope_head_dim, 2),
        ];
        for (field, value, step) in checks {
            if value == 0 || step == 0 || !value.is_multiple_of(step) {
                return Err(invalid(field, "is zero or not a multiple of its block"));
            }
        }
        if self.rope_head_dim > self.head_dim.min(self.index_head_dim) {
            return Err(invalid("rope_head_dim", "is wider than a head"));
        }
        if self.n_activated_experts < 2 || self.n_activated_experts > self.n_routed_experts {
            return Err(invalid(
                "n_activated_experts",
                "must be 2 up to all experts",
            ));
        }
        if self.window_size == 0 || self.index_topk == 0 || self.hc_mult == 0 {
            return Err(invalid(
                "window_size",
                "window, top-k and streams must be positive",
            ));
        }
        if self.swiglu_limit <= 0.0 {
            return Err(invalid("swiglu_limit", "must be positive"));
        }
        if let Some(candidates) = &self.candidates
            && (candidates.topk_blocks == 0 || candidates.block_size == 0)
        {
            return Err(invalid("candidate_topk_blocks", "must be positive"));
        }
        if let Some(engram) = &self.engram
            && (engram.max_ngram_size < 2
                || engram.n_heads == 0
                || engram.compressed_vocab_size == 0
                || !engram.head_dim.is_multiple_of(QUANT_BLOCK)
                || engram.num_embeddings.len() != engram.layer_ids.len()
                || engram.layer_ids.iter().any(|id| *id >= self.n_layers))
        {
            return Err(invalid(
                "engram_layer_ids",
                "the engram fields do not fit together",
            ));
        }
        Ok(())
    }

    /// Coefficients per sublayer: pre, post and the stream matrix.
    pub fn mix_width(&self) -> usize {
        (2 + self.hc_mult) * self.hc_mult
    }
}

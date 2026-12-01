use std::collections::BTreeMap;
use std::path::PathBuf;

use super::error::OracleError;

pub const ENV_ROOT: &str = "ATLAS_DEEPSEEK_V4_ROOT";
pub const ENV_NUMERICS: &str = "ATLAS_ORACLE_NUMERICS";
pub const ENV_TOKEN: &str = "ATLAS_ORACLE_TOKEN";
pub const ENV_LAYERS: &str = "ATLAS_ORACLE_LAYERS";
pub const ENV_PIN_ROUTING: &str = "ATLAS_ORACLE_PIN_ROUTING";
pub const ENV_DUMP_DIR: &str = "ATLAS_ORACLE_DUMP_DIR";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NumericsMode {
    /// Exact f32 dequantisation of every weight, f32 compute, no activation
    /// quantisation, no BF16 rounding.
    F32,
    /// The upstream QAT reference: FP8 `act_quant` before every quantised
    /// GEMM, BF16 rounding at every `.to(bf16)` / `type_as` boundary, KV
    /// non-RoPE 1x64 fake-quant.
    UpstreamQat,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScoreFunc {
    Softmax,
    Sigmoid,
    SqrtSoftplus,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ModelArgs {
    pub dtype: String,
    pub scale_fmt: Option<String>,
    pub expert_dtype: Option<String>,
    pub scale_dtype: String,
    pub vocab_size: usize,
    pub dim: usize,
    pub moe_inter_dim: usize,
    pub n_layers: usize,
    pub n_hash_layers: usize,
    pub n_heads: usize,
    pub n_routed_experts: usize,
    pub n_shared_experts: usize,
    pub n_activated_experts: usize,
    pub score_func: ScoreFunc,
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
    pub compress_rope_theta: f64,
    pub original_seq_len: usize,
    pub rope_theta: f64,
    pub rope_factor: f64,
    pub beta_fast: f64,
    pub beta_slow: f64,
    pub index_n_heads: usize,
    pub index_head_dim: usize,
    pub index_topk: usize,
    pub hc_mult: usize,
    pub hc_sinkhorn_iters: usize,
    pub hc_eps: f32,
}

const ACCEPTED_UNUSED_KEYS: [&str; 3] = ["max_batch_size", "max_seq_len", "n_mtp_layers"];

struct Fields<'a>(&'a serde_json::Map<String, serde_json::Value>);

impl Fields<'_> {
    fn uint(&self, key: &'static str, default: usize) -> Result<usize, OracleError> {
        match self.0.get(key) {
            None => Ok(default),
            Some(value) => match value.as_u64() {
                Some(number) => Ok(number as usize),
                None => Err(OracleError::InvalidConfig {
                    field: key,
                    reason: "expected a non-negative integer",
                }),
            },
        }
    }

    fn float(&self, key: &'static str, default: f64) -> Result<f64, OracleError> {
        match self.0.get(key) {
            None => Ok(default),
            Some(value) => match value.as_f64() {
                Some(number) => Ok(number),
                None => Err(OracleError::InvalidConfig {
                    field: key,
                    reason: "expected a number",
                }),
            },
        }
    }

    fn text(&self, key: &'static str, default: &str) -> Result<String, OracleError> {
        match self.0.get(key) {
            None => Ok(default.to_owned()),
            Some(value) => match value.as_str() {
                Some(text) => Ok(text.to_owned()),
                None => Err(OracleError::InvalidConfig {
                    field: key,
                    reason: "expected a string",
                }),
            },
        }
    }

    fn optional_text(
        &self,
        key: &'static str,
        default: Option<&str>,
    ) -> Result<Option<String>, OracleError> {
        match self.0.get(key) {
            None => Ok(default.map(str::to_owned)),
            Some(serde_json::Value::Null) => Ok(None),
            Some(value) => match value.as_str() {
                Some(text) => Ok(Some(text.to_owned())),
                None => Err(OracleError::InvalidConfig {
                    field: key,
                    reason: "expected a string or null",
                }),
            },
        }
    }
}

impl ModelArgs {
    /// Parses `ModelArgs(**json.load(f))`. Unknown keys are rejected, exactly
    /// as the dataclass constructor would.
    pub fn from_json_str(text: &str) -> Result<Self, OracleError> {
        let value: serde_json::Value = match serde_json::from_str(text) {
            Ok(value) => value,
            Err(_) => {
                return Err(OracleError::Json {
                    context: "model config",
                });
            }
        };
        let map = match value.as_object() {
            Some(map) => map,
            None => {
                return Err(OracleError::InvalidConfig {
                    field: "config",
                    reason: "expected a json object",
                });
            }
        };
        const KNOWN: [&str; 36] = [
            "dtype",
            "scale_fmt",
            "expert_dtype",
            "scale_dtype",
            "vocab_size",
            "dim",
            "moe_inter_dim",
            "n_layers",
            "n_hash_layers",
            "n_heads",
            "n_routed_experts",
            "n_shared_experts",
            "n_activated_experts",
            "score_func",
            "route_scale",
            "swiglu_limit",
            "q_lora_rank",
            "head_dim",
            "rope_head_dim",
            "norm_eps",
            "o_groups",
            "o_lora_rank",
            "window_size",
            "compress_ratios",
            "compress_rope_theta",
            "original_seq_len",
            "rope_theta",
            "rope_factor",
            "beta_fast",
            "beta_slow",
            "index_n_heads",
            "index_head_dim",
            "index_topk",
            "hc_mult",
            "hc_sinkhorn_iters",
            "hc_eps",
        ];
        for key in map.keys() {
            if !KNOWN.contains(&key.as_str()) && !ACCEPTED_UNUSED_KEYS.contains(&key.as_str()) {
                return Err(OracleError::InvalidConfig {
                    field: "config",
                    reason: "unknown key (ModelArgs would raise TypeError)",
                });
            }
        }
        let f = Fields(map);
        let score_func = match f.text("score_func", "sqrtsoftplus")?.as_str() {
            "softmax" => ScoreFunc::Softmax,
            "sigmoid" => ScoreFunc::Sigmoid,
            "sqrtsoftplus" => ScoreFunc::SqrtSoftplus,
            _ => {
                return Err(OracleError::InvalidConfig {
                    field: "score_func",
                    reason: "expected softmax, sigmoid or sqrtsoftplus",
                });
            }
        };
        let compress_ratios = match map.get("compress_ratios") {
            None => vec![0, 0, 4, 128, 4, 128, 4, 0],
            Some(value) => {
                let mut ratios = Vec::new();
                match value.as_array() {
                    Some(items) => {
                        for item in items {
                            match item.as_u64() {
                                Some(ratio) => ratios.push(ratio as usize),
                                None => {
                                    return Err(OracleError::InvalidConfig {
                                        field: "compress_ratios",
                                        reason: "expected non-negative integers",
                                    });
                                }
                            }
                        }
                    }
                    None => {
                        return Err(OracleError::InvalidConfig {
                            field: "compress_ratios",
                            reason: "expected an array",
                        });
                    }
                }
                ratios
            }
        };
        Ok(Self {
            dtype: f.text("dtype", "fp8")?,
            scale_fmt: f.optional_text("scale_fmt", Some("ue8m0"))?,
            expert_dtype: f.optional_text("expert_dtype", None)?,
            scale_dtype: f.text("scale_dtype", "fp8")?,
            vocab_size: f.uint("vocab_size", 129280)?,
            dim: f.uint("dim", 4096)?,
            moe_inter_dim: f.uint("moe_inter_dim", 4096)?,
            n_layers: f.uint("n_layers", 7)?,
            n_hash_layers: f.uint("n_hash_layers", 0)?,
            n_heads: f.uint("n_heads", 64)?,
            n_routed_experts: f.uint("n_routed_experts", 8)?,
            n_shared_experts: f.uint("n_shared_experts", 1)?,
            n_activated_experts: f.uint("n_activated_experts", 2)?,
            score_func,
            route_scale: f.float("route_scale", 1.0)? as f32,
            swiglu_limit: f.float("swiglu_limit", 0.0)? as f32,
            q_lora_rank: f.uint("q_lora_rank", 1024)?,
            head_dim: f.uint("head_dim", 512)?,
            rope_head_dim: f.uint("rope_head_dim", 64)?,
            norm_eps: f.float("norm_eps", 1e-6)? as f32,
            o_groups: f.uint("o_groups", 8)?,
            o_lora_rank: f.uint("o_lora_rank", 1024)?,
            window_size: f.uint("window_size", 128)?,
            compress_ratios,
            compress_rope_theta: f.float("compress_rope_theta", 40000.0)?,
            original_seq_len: f.uint("original_seq_len", 0)?,
            rope_theta: f.float("rope_theta", 10000.0)?,
            rope_factor: f.float("rope_factor", 40.0)?,
            beta_fast: f.float("beta_fast", 32.0)?,
            beta_slow: f.float("beta_slow", 1.0)?,
            index_n_heads: f.uint("index_n_heads", 64)?,
            index_head_dim: f.uint("index_head_dim", 128)?,
            index_topk: f.uint("index_topk", 512)?,
            hc_mult: f.uint("hc_mult", 4)?,
            hc_sinkhorn_iters: f.uint("hc_sinkhorn_iters", 20)?,
            hc_eps: f.float("hc_eps", 1e-6)? as f32,
        })
    }

    /// Rejects configurations the scalar translation does not cover (non-FP8
    /// dense weights, non-FP4 experts, FP32 scales) and dimensions the
    /// `act_quant` / GEMM block layouts cannot take. The reference would assert
    /// or mis-shape on the same inputs.
    pub fn validate(&self) -> Result<(), OracleError> {
        let invalid = |field: &'static str, reason: &'static str| {
            Err(OracleError::InvalidConfig { field, reason })
        };
        if self.dtype != "fp8" {
            return invalid("dtype", "only fp8 dense weights are translated");
        }
        if self.scale_dtype != "fp8" {
            return invalid("scale_dtype", "only UE8M0 scales are translated");
        }
        if self.expert_dtype.as_deref() != Some("fp4") {
            return invalid("expert_dtype", "only fp4 experts are translated");
        }
        if self.n_shared_experts != 1 {
            return invalid("n_shared_experts", "model.py:626 asserts exactly one");
        }
        if self.n_layers == 0 || self.compress_ratios.len() < self.n_layers {
            return invalid("compress_ratios", "needs one entry per layer");
        }
        if self.n_activated_experts == 0 || self.n_activated_experts > self.n_routed_experts {
            return invalid("n_activated_experts", "must be in 1..=n_routed_experts");
        }
        if self.hc_mult == 0 || self.hc_sinkhorn_iters == 0 {
            return invalid("hc_mult", "hc_mult and hc_sinkhorn_iters must be positive");
        }
        if self.n_hash_layers > self.n_layers {
            return invalid("n_hash_layers", "exceeds n_layers");
        }
        if self.rope_head_dim == 0
            || !self.rope_head_dim.is_multiple_of(2)
            || self.head_dim <= self.rope_head_dim
        {
            return invalid("rope_head_dim", "must be even and smaller than head_dim");
        }
        if !(self.head_dim - self.rope_head_dim).is_multiple_of(64) {
            return invalid("head_dim", "non-RoPE KV dims must be a multiple of 64");
        }
        if self.n_heads == 0 || self.o_groups == 0 || !self.n_heads.is_multiple_of(self.o_groups) {
            return invalid("o_groups", "n_heads must be divisible by o_groups");
        }
        for (field, value) in [
            ("dim", self.dim),
            ("q_lora_rank", self.q_lora_rank),
            ("moe_inter_dim", self.moe_inter_dim),
            ("o_lora_rank", self.o_groups * self.o_lora_rank),
        ] {
            if value == 0 || value % 128 != 0 {
                return invalid(field, "act_quant input widths must be multiples of 128");
            }
        }
        if self.vocab_size == 0 {
            return invalid("vocab_size", "must be positive");
        }
        Ok(())
    }

    /// `mix_hc = (2 + hc_mult) * hc_mult` (`model.py:663`).
    pub fn mix_hc(&self) -> usize {
        (2 + self.hc_mult) * self.hc_mult
    }
}

#[derive(Debug, Clone)]
pub struct OracleSettings {
    pub root: PathBuf,
    pub numerics: NumericsMode,
    pub token: u32,
    pub layers: Option<usize>,
    pub pin_routing: BTreeMap<usize, Vec<usize>>,
    pub dump_dir: Option<PathBuf>,
}

impl OracleSettings {
    /// Builds settings from a variable lookup (so unit tests never touch the
    /// process environment). Empty values count as unset.
    pub fn from_lookup(lookup: &dyn Fn(&str) -> Option<String>) -> Result<Self, OracleError> {
        let get = |var: &str| lookup(var).filter(|value| !value.is_empty());
        let root = match get(ENV_ROOT) {
            Some(root) => PathBuf::from(root),
            None => return Err(OracleError::MissingEnv { var: ENV_ROOT }),
        };
        let numerics = match get(ENV_NUMERICS).as_deref() {
            None | Some("f32") => NumericsMode::F32,
            Some("upstream-qat") => NumericsMode::UpstreamQat,
            Some(_) => {
                return Err(OracleError::InvalidEnv {
                    var: ENV_NUMERICS,
                    reason: "expected f32 or upstream-qat",
                });
            }
        };
        let token = match get(ENV_TOKEN) {
            None => 0,
            Some(text) => match text.parse::<u32>() {
                Ok(token) => token,
                Err(_) => {
                    return Err(OracleError::InvalidEnv {
                        var: ENV_TOKEN,
                        reason: "expected a non-negative integer token id",
                    });
                }
            },
        };
        let layers = match get(ENV_LAYERS) {
            None => None,
            Some(text) => match text.parse::<usize>() {
                Ok(layers) if layers >= 1 => Some(layers),
                _ => {
                    return Err(OracleError::InvalidEnv {
                        var: ENV_LAYERS,
                        reason: "expected an integer >= 1",
                    });
                }
            },
        };
        let pin_routing = match get(ENV_PIN_ROUTING) {
            None => BTreeMap::new(),
            Some(text) => parse_pin_routing(&text)?,
        };
        Ok(Self {
            root,
            numerics,
            token,
            layers,
            pin_routing,
            dump_dir: get(ENV_DUMP_DIR).map(PathBuf::from),
        })
    }
}

fn parse_pin_routing(text: &str) -> Result<BTreeMap<usize, Vec<usize>>, OracleError> {
    let invalid = |reason: &'static str| OracleError::InvalidEnv {
        var: ENV_PIN_ROUTING,
        reason,
    };
    let value: serde_json::Value = match serde_json::from_str(text) {
        Ok(value) => value,
        Err(_) => return Err(invalid("expected inline json")),
    };
    let object = match value.as_object() {
        Some(object) => object,
        None => return Err(invalid("expected a json object of layer -> ids")),
    };
    let mut pins = BTreeMap::new();
    for (key, ids) in object {
        let layer = match key.parse::<usize>() {
            Ok(layer) => layer,
            Err(_) => return Err(invalid("layer keys must be non-negative integers")),
        };
        let items = match ids.as_array() {
            Some(items) => items,
            None => return Err(invalid("each layer maps to an array of expert ids")),
        };
        let mut parsed = Vec::new();
        for item in items {
            match item.as_u64() {
                Some(id) => parsed.push(id as usize),
                None => return Err(invalid("expert ids must be non-negative integers")),
            }
        }
        pins.insert(layer, parsed);
    }
    Ok(pins)
}

//! The model: checkpoint + resident dense weights, and the per-token step.
use std::path::Path;

use super::attention::{KvCache, attention_step_keys};
use super::config::{IndexerConfig, LayerKind, Qwen4Config};
use super::gated_delta_net::{GdnState, gdn_step};
use super::hyper_connection::{hyper_mix, hyper_residual};
use super::indexer::{IndexerState, IndexerWeights, indexer_step};
use super::math::{Precision, Summation};
use super::moe::moe_step_forced;
use super::norms::rms_norm;
use super::packed::{detect_pack, load_packed_expert};
use super::ple::{PleState, ple_apply, ple_rows};
use super::weights::{
    Mixer, PREFIX, Weights, load_expert, load_mat, load_vec, read_ple_rows, read_rows,
};
use crate::error::OracleError;
use crate::safetensors::Checkpoint;

#[derive(Debug, Clone, PartialEq)]
pub enum StageData {
    F32(Vec<f32>),
    /// Router expert ids.
    I32(Vec<i32>),
}

#[derive(Debug, Clone)]
pub struct StepOutput {
    pub logits: Vec<f32>,
    /// Per-stage tensors in execution order when capture was requested:
    /// `embedding`, `L{ii}_attn_in|attn_out|mlp_in|router_logits|router_ids|
    /// router_weights|moe_out|stream_out`, `L{ii}_ple`, `L{ii}_index_groups`, `final_hidden`,
    /// `logits`. Empty otherwise.
    pub stages: Vec<(String, StageData)>,
}

impl StepOutput {
    pub fn stage(&self, name: &str) -> Option<&StageData> {
        self.stages.iter().find(|(n, _)| n == name).map(|(_, d)| d)
    }
}

#[derive(Clone)]
enum LayerState {
    Gdn(GdnState),
    Attention(KvCache, IndexerState),
}

/// Recurrent state of one sequence. After an `Err` from `step` the state is
/// unspecified and must be discarded.
#[derive(Clone)]
pub struct Qwen4State {
    position: usize,
    layers: Vec<LayerState>,
    ple: Vec<Option<PleState>>,
}

impl Qwen4State {
    /// Number of tokens consumed so far.
    pub fn position(&self) -> usize {
        self.position
    }

    /// Marks the token as consumed (used by `step`, and by callers that run
    /// layers one at a time through `layer_forward`).
    pub fn advance(&mut self) {
        self.position += 1;
    }
}

pub struct Qwen4Model {
    pub config: Qwen4Config,
    pub indexer: IndexerConfig,
    pub mode: Precision,
    /// Order of the long reductions listed in `Summation`'s users (mat-vec
    /// products of every layer, lm head, hyper-connection mix and its norm).
    pub summation: Summation,
    checkpoint: Checkpoint,
    weights: Weights,
    /// The checkpoint root holds a validated `quant_manifest.json`: routed
    /// experts are read from the 4-bit pack.
    packed: bool,
}

impl Qwen4Model {
    /// Opens a checkpoint directory (`config.json`, the shard index and
    /// shards) and reads every dense weight once.
    pub fn open(root: &Path, mode: Precision) -> Result<Self, OracleError> {
        Self::open_with(root, mode, Summation::Sequential)
    }

    /// `open` with the summation order of the long reductions.
    pub fn open_with(
        root: &Path,
        mode: Precision,
        summation: Summation,
    ) -> Result<Self, OracleError> {
        let text = std::fs::read_to_string(root.join("config.json"))
            .map_err(|e| OracleError::io("read config", &e))?;
        let config = Qwen4Config::from_json(&text)?;
        let indexer = IndexerConfig::from_json(&text)?;
        let packed = detect_pack(root)?;
        let checkpoint = Checkpoint::open(root)?;
        let weights = Weights::load(&checkpoint, &config, &indexer)?;
        Ok(Self {
            config,
            indexer,
            mode,
            summation,
            checkpoint,
            weights,
            packed,
        })
    }

    pub fn indexer_weights(&self, layer: usize) -> Option<&IndexerWeights> {
        match &self.weights.layers.get(layer)?.mixer {
            Mixer::Attention(_, w) => Some(w),
            Mixer::Gdn(_) => None,
        }
    }

    pub fn new_state(&self) -> Qwen4State {
        let cfg = &self.config;
        Qwen4State {
            position: 0,
            layers: cfg
                .layers
                .iter()
                .map(|kind| match kind {
                    LayerKind::LinearAttention => LayerState::Gdn(GdnState::new(cfg)),
                    LayerKind::FullAttention => {
                        LayerState::Attention(KvCache::default(), IndexerState::default())
                    }
                })
                .collect(),
            ple: (0..cfg.layers.len())
                .map(|i| cfg.ple_layers.contains(&i).then(|| PleState::new(cfg)))
                .collect(),
        }
    }

    /// Consumes one token and returns the next-token logits (and the stage
    /// tensors when `capture`).
    pub fn step(
        &self,
        state: &mut Qwen4State,
        token: u32,
        capture: bool,
    ) -> Result<StepOutput, OracleError> {
        let cfg = &self.config;
        let mode = self.mode;
        let order = self.summation;
        if token as usize >= cfg.vocab_size {
            return Err(OracleError::InvalidToken {
                token,
                vocab_size: cfg.vocab_size,
            });
        }
        if state.position >= cfg.max_context {
            return Err(OracleError::ContextExceeded {
                position: state.position,
                limit: cfg.max_context,
            });
        }
        let mut stages: Vec<(String, StageData)> = Vec::new();
        let emb = self.embedding(token)?;
        if capture {
            stages.push(("embedding".into(), StageData::F32(emb.clone())));
        }
        let mut h = self.stream_bundle(&emb);
        for i in 0..self.weights.layers.len() {
            h = self.layer_forward(state, i, token, &h, None, capture, &mut stages)?;
        }
        state.advance();
        let final_hidden = hyper_mix(cfg, &self.weights.final_mixer, &h, false, mode, order).mixed;
        let logits = self.weights.lm_head.linear(&final_hidden, mode, order);
        if capture {
            stages.push(("final_hidden".into(), StageData::F32(final_hidden)));
            stages.push(("logits".into(), StageData::F32(logits.clone())));
        }
        Ok(StepOutput { logits, stages })
    }

    /// The logits of a stream bundle: the final stream collapse, then the
    /// language-model head.
    pub fn collapse_logits(&self, h: &[f32]) -> Vec<f32> {
        let (cfg, mode, order) = (&self.config, self.mode, self.summation);
        let collapsed = hyper_mix(cfg, &self.weights.final_mixer, h, false, mode, order).mixed;
        self.weights.lm_head.linear(&collapsed, mode, order)
    }

    /// The `mtp.` draft head's input bundle from the trunk streams `hidden`
    /// and the embedding of `token`: `r(fc_hidden(hnorm(h)_s) + fc_embedding(enorm(e)))`
    /// for every stream `s`.
    pub fn draft_input(&self, hidden: &[f32], token: u32) -> Result<Vec<f32>, OracleError> {
        let (cfg, mode, order) = (&self.config, self.mode, self.summation);
        let width = cfg.stream_width();
        let load = |name: &str, shape: &[usize]| load_vec(&self.checkpoint, name, shape);
        let enorm = load("mtp.pre_fc_norm_embedding.weight", &[cfg.hidden])?;
        let hnorm = load("mtp.pre_fc_norm_hidden.weight", &[width])?;
        let e_proj = load_mat(
            &self.checkpoint,
            "mtp.fc_embedding.weight",
            cfg.hidden,
            cfg.hidden,
        )?;
        let h_proj = load_mat(
            &self.checkpoint,
            "mtp.fc_hidden.weight",
            cfg.hidden,
            cfg.hidden,
        )?;
        let e = rms_norm(&self.embedding(token)?, &enorm, cfg.hidden, cfg.eps, mode);
        let e = e_proj.linear(&e, mode, order);
        let normed = rms_norm(hidden, &hnorm, cfg.hidden, cfg.eps, mode);
        let mut out = Vec::with_capacity(width);
        for stream in normed.chunks(cfg.hidden) {
            let p = h_proj.linear(stream, mode, order);
            out.extend(p.iter().zip(&e).map(|(a, b)| mode.r(a + b)));
        }
        Ok(out)
    }

    /// The embedding row of `token` (not scaled).
    pub fn embedding(&self, token: u32) -> Result<Vec<f32>, OracleError> {
        read_rows(
            &self.checkpoint,
            &format!("{PREFIX}embed_tokens.weight"),
            token as usize,
            1,
            self.config.hidden,
        )
    }

    /// The initial stream bundle: the embedding repeated `hc_count` times.
    pub fn stream_bundle(&self, embedding: &[f32]) -> Vec<f32> {
        embedding
            .iter()
            .copied()
            .cycle()
            .take(self.config.stream_width())
            .collect()
    }

    /// Runs layer `layer` for the token at `state.position` from the stream
    /// bundle `h`, returns the new bundle and (when `capture`) appends the
    /// layer's stages. `forced` replaces the router selection with
    /// `(ids, weights)`. Does not advance the position: call
    /// `Qwen4State::advance` after the last layer of a token. Layers must be
    /// run in order, once per token, for the recurrent state to stay valid.
    #[allow(clippy::too_many_arguments)]
    pub fn layer_forward(
        &self,
        state: &mut Qwen4State,
        layer: usize,
        token: u32,
        h: &[f32],
        forced: Option<(&[usize], &[f32])>,
        capture: bool,
        stages: &mut Vec<(String, StageData)>,
    ) -> Result<Vec<f32>, OracleError> {
        let cfg = &self.config;
        let mode = self.mode;
        let order = self.summation;
        let i = layer;
        let lw = &self.weights.layers[i];
        let mut h = h.to_vec();
        let mut put = |name: String, data: &dyn Fn() -> StageData| {
            if capture {
                stages.push((name, data()));
            }
        };
        let tag = format!("L{i:02}_");
        if let (Some(pw), Some(ps)) = (&lw.ple, state.ple[i].as_mut()) {
            let rows = ple_rows(cfg, pw, ps, token);
            let table = read_ple_rows(&self.checkpoint, cfg, i, &rows)?;
            let p = ple_apply(cfg, pw, ps, &h, &table, mode);
            put(format!("{tag}ple"), &|| StageData::F32(p.clone()));
            for (x, y) in h.iter_mut().zip(&p) {
                *x = mode.r(*x + y);
            }
        }
        let mix = hyper_mix(cfg, &lw.attn_hc, &h, true, mode, order);
        put(format!("{tag}attn_in"), &|| {
            StageData::F32(mix.mixed.clone())
        });
        let attn = match (&lw.mixer, &mut state.layers[i]) {
            (Mixer::Gdn(w), LayerState::Gdn(st)) => gdn_step(cfg, w, st, &mix.mixed, mode, order),
            (Mixer::Attention(w, iw), LayerState::Attention(kv, ist)) => {
                let (x, pos) = (&mix.mixed, state.position);
                let visible = indexer_step(cfg, &self.indexer, iw, ist, x, pos, mode, order);
                if let Some(sel) = &ist.last {
                    put(format!("{tag}index_groups"), &|| {
                        StageData::I32(sel.groups.iter().map(|g| *g as i32).collect())
                    });
                }
                attention_step_keys(cfg, w, kv, x, pos, visible.as_deref(), mode, order)
            }
            _ => {
                return Err(OracleError::InvalidShape {
                    what: "layer state kind",
                });
            }
        };
        put(format!("{tag}attn_out"), &|| StageData::F32(attn.clone()));
        h = hyper_residual(cfg, &h, &attn, &mix.inject, mode);
        let mix = hyper_mix(cfg, &lw.mlp_hc, &h, true, mode, order);
        put(format!("{tag}mlp_in"), &|| {
            StageData::F32(mix.mixed.clone())
        });
        let moe = moe_step_forced(cfg, &lw.moe, &mix.mixed, mode, order, forced, &mut |e| {
            if self.packed {
                load_packed_expert(&self.checkpoint, cfg, i, e)
            } else {
                load_expert(&self.checkpoint, cfg, i, e)
            }
        })?;
        put(format!("{tag}router_logits"), &|| {
            StageData::F32(moe.router_logits.clone())
        });
        put(format!("{tag}router_ids"), &|| {
            StageData::I32(moe.router_ids.iter().map(|e| *e as i32).collect())
        });
        put(format!("{tag}router_weights"), &|| {
            StageData::F32(moe.router_weights.clone())
        });
        put(format!("{tag}moe_out"), &|| StageData::F32(moe.out.clone()));
        h = hyper_residual(cfg, &h, &moe.out, &mix.inject, mode);
        put(format!("{tag}stream_out"), &|| StageData::F32(h.clone()));
        Ok(h)
    }
}

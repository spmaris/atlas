//! `Transformer.forward` and `Block.forward` (model.py:909-1275) for one text.
use std::path::Path;

use crate::config::NumericsMode;
use crate::error::OracleError;
use crate::safetensors::Checkpoint;

use super::attention::{Attention, LayerMemory, Published};
use super::config::DeepSeekV41Config;
use super::engram::Engram;
use super::hashing::{NgramHash, TokenClasses};
use super::hyper_connection::{HyperConnection, collapse, expand, initial_pre_mix};
use super::loading;
use super::math::rms_norm;
use super::matrix::{DenseMatrix, QuantFormat};
use super::moe::{Expert, Router};
use super::trace::{AttentionTrace, EngramTrace, LayerTrace, MoeTrace, PositionTrace};

struct Layer {
    /// The Engram module and its index among the Engram layers.
    engram: Option<(usize, Engram)>,
    attention_mix: HyperConnection,
    attention_norm: Vec<f32>,
    attention: Attention,
    moe_mix: HyperConnection,
    moe_norm: Vec<f32>,
    router: Router,
    shared_expert: Expert,
}

pub struct DeepSeekV41Model {
    pub config: DeepSeekV41Config,
    checkpoint: Checkpoint,
    mode: NumericsMode,
    hash: Option<NgramHash>,
    embedding: DenseMatrix,
    layers: Vec<Layer>,
    final_norm: Vec<f32>,
    head: DenseMatrix,
}

/// Everything carried from one call to the next.
#[derive(Debug, Clone)]
pub struct DeepSeekV41State {
    position: usize,
    /// Token classes since the start of the text.
    classes: Vec<u32>,
    memories: Vec<LayerMemory>,
}

impl DeepSeekV41State {
    pub fn position(&self) -> usize {
        self.position
    }

    pub fn memory(&self, layer: usize) -> &LayerMemory {
        &self.memories[layer]
    }
}

/// One position on its way through the layers.
struct Flow {
    streams: Vec<f32>,
    pre_mix: Vec<f32>,
    traces: Vec<LayerTrace>,
}

fn load_layer(
    checkpoint: &Checkpoint,
    config: &DeepSeekV41Config,
    layer: usize,
    role: super::roles::LayerRole,
    mode: NumericsMode,
) -> Result<Layer, OracleError> {
    let mut engram = None;
    if let Some(settings) = &config.engram
        && let Some(table) = settings.layer_ids.iter().position(|id| *id == layer)
    {
        engram = match loading::load_engram(checkpoint, config, settings, layer) {
            Ok(module) => Some((table, module)),
            Err(error) => return Err(error),
        };
    }
    let attention = match loading::load_attention(checkpoint, config, layer, role, mode) {
        Ok(attention) => attention,
        Err(error) => return Err(error),
    };
    let attention_mix = match loading::load_hyper_connection(checkpoint, config, layer, "attn") {
        Ok(mix) => mix,
        Err(error) => return Err(error),
    };
    let moe_mix = match loading::load_hyper_connection(checkpoint, config, layer, "ffn") {
        Ok(mix) => mix,
        Err(error) => return Err(error),
    };
    let router = match loading::load_router(checkpoint, config, layer) {
        Ok(router) => router,
        Err(error) => return Err(error),
    };
    let shared = format!("layers.{layer}.ffn.shared_experts.");
    let shared_expert = match loading::load_expert(checkpoint, config, &shared, QuantFormat::Fp8) {
        Ok(expert) => expert,
        Err(error) => return Err(error),
    };
    let norm = |name: &str| {
        loading::read_floats(checkpoint, &format!("layers.{layer}.{name}"), &[config.dim])
    };
    match (norm("attn_norm.weight"), norm("ffn_norm.weight")) {
        (Ok(attention_norm), Ok(moe_norm)) => Ok(Layer {
            engram,
            attention_mix,
            attention_norm,
            attention,
            moe_mix,
            moe_norm,
            router,
            shared_expert,
        }),
        (Err(error), _) | (_, Err(error)) => Err(error),
    }
}

impl DeepSeekV41Model {
    /// Opens a checkpoint directory. `classes` is needed when the model has
    /// Engram layers.
    pub fn load(
        directory: &Path,
        config: DeepSeekV41Config,
        classes: &TokenClasses,
        mode: NumericsMode,
    ) -> Result<Self, OracleError> {
        let checkpoint = match Checkpoint::open(directory) {
            Ok(checkpoint) => checkpoint,
            Err(error) => return Err(error),
        };
        let hash = match &config.engram {
            Some(engram) => match NgramHash::new(engram, classes) {
                Ok(hash) => Some(hash),
                Err(error) => return Err(error),
            },
            None => None,
        };
        let roles = match config.layer_roles() {
            Ok(roles) => roles,
            Err(error) => return Err(error),
        };
        let mut layers = Vec::with_capacity(roles.len());
        for (layer, role) in roles.into_iter().enumerate() {
            match load_layer(&checkpoint, &config, layer, role, mode) {
                Ok(layer) => layers.push(layer),
                Err(error) => return Err(error),
            }
        }
        let table = [config.vocab_size, config.dim];
        let read = |name: &str, shape: &[usize]| loading::read_floats(&checkpoint, name, shape);
        match (
            read("embed.weight", &table),
            read("head.weight", &table),
            read("norm.weight", &[config.dim]),
        ) {
            (Ok(embedding), Ok(head), Ok(final_norm)) => {
                let inp = config.dim;
                Ok(Self {
                    embedding: DenseMatrix {
                        inp,
                        values: embedding,
                    },
                    head: DenseMatrix { inp, values: head },
                    config,
                    checkpoint,
                    mode,
                    hash,
                    layers,
                    final_norm,
                })
            }
            (Err(error), _, _) | (_, Err(error), _) | (_, _, Err(error)) => Err(error),
        }
    }

    pub fn hash(&self) -> Option<&NgramHash> {
        self.hash.as_ref()
    }

    pub fn new_state(&self) -> DeepSeekV41State {
        DeepSeekV41State {
            position: 0,
            classes: Vec::new(),
            memories: vec![LayerMemory::new(self.config.window_size); self.layers.len()],
        }
    }

    /// Evaluates `tokens` after what `state` holds: any number of tokens at
    /// Evaluates `tokens` after what `state` holds: any number of tokens at
    /// the start of a text, one token per call after that. `state` is of no use
    /// after an error.
    pub fn forward(
        &self,
        state: &mut DeepSeekV41State,
        tokens: &[u32],
    ) -> Result<Vec<PositionTrace>, OracleError> {
        if tokens.is_empty() {
            return Err(OracleError::EmptySequence);
        }
        if state.position > 0 && tokens.len() > 1 {
            return Err(OracleError::ChunkAfterStart {
                position: state.position,
                tokens: tokens.len(),
            });
        }
        let invalid_token = |token: u32| OracleError::InvalidToken {
            token,
            vocab_size: self.config.vocab_size,
        };
        let mut classes = state.classes.clone();
        for token in tokens {
            if *token as usize >= self.config.vocab_size {
                return Err(invalid_token(*token));
            }
            if let Some(hash) = &self.hash {
                match hash.class(*token) {
                    Some(class) => classes.push(class),
                    None => return Err(invalid_token(*token)),
                }
            }
        }
        state.classes = classes;
        let mut flows: Vec<Flow> = tokens
            .iter()
            .map(|token| Flow {
                streams: self
                    .embedding
                    .row(*token as usize)
                    .repeat(self.config.hc_mult),
                pre_mix: initial_pre_mix(self.config.hc_mult),
                traces: Vec::with_capacity(self.layers.len()),
            })
            .collect();
        let mut published = Published::default();
        for index in 0..self.layers.len() {
            match self.run_layer(index, state, &mut flows, &mut published) {
                Ok(()) => {}
                Err(error) => return Err(error),
            }
        }
        state.position += tokens.len();
        Ok(flows.into_iter().map(|flow| self.finish(flow)).collect())
    }

    fn finish(&self, flow: Flow) -> PositionTrace {
        let collapsed = collapse(&flow.streams, &flow.pre_mix, self.mode);
        let hidden = rms_norm(
            &collapsed,
            &self.final_norm,
            self.config.norm_eps,
            self.mode,
        );
        PositionTrace {
            logits: self.head.product(&hidden),
            hidden,
            layers: flow.traces,
        }
    }

    /// `Block.forward`: the mix a sublayer computes collapses the streams for
    /// the next sublayer.
    fn run_layer(
        &self,
        index: usize,
        state: &mut DeepSeekV41State,
        flows: &mut [Flow],
        published: &mut Published,
    ) -> Result<(), OracleError> {
        let layer = &self.layers[index];
        let (mode, eps) = (self.mode, self.config.norm_eps);
        let engrams = match self.apply_engram(layer, state, flows) {
            Ok(traces) => traces,
            Err(error) => return Err(error),
        };
        let inputs: Vec<Vec<f32>> = flows
            .iter()
            .map(|flow| {
                let collapsed = collapse(&flow.streams, &flow.pre_mix, mode);
                rms_norm(&collapsed, &layer.attention_norm, eps, mode)
            })
            .collect();
        let attentions: Vec<AttentionTrace> = layer.attention.forward(
            index,
            &inputs,
            state.position,
            &mut state.memories,
            published,
            mode,
        );
        let steps = flows.iter_mut().zip(engrams).zip(inputs).zip(attentions);
        for (((flow, engram), attention_input), attention) in steps {
            let attention_mixes = layer.attention_mix.mixes(&flow.streams);
            let middle = expand(&attention.output, &flow.streams, &attention_mixes, mode);
            let moe_mixes = layer.moe_mix.mixes(&middle);
            let collapsed = collapse(&middle, &attention_mixes.pre, mode);
            let moe_input = rms_norm(&collapsed, &layer.moe_norm, eps, mode);
            let moe = match self.run_moe(index, &moe_input) {
                Ok(moe) => moe,
                Err(error) => return Err(error),
            };
            let output = expand(&moe.output, &middle, &moe_mixes, mode);
            let input = std::mem::replace(&mut flow.streams, output.clone());
            flow.pre_mix.clone_from(&moe_mixes.pre);
            flow.traces.push(LayerTrace {
                engram,
                input,
                attention_input,
                attention,
                middle,
                moe_input,
                moe,
                output,
                pre_mix: moe_mixes.pre,
            });
        }
        Ok(())
    }

    fn apply_engram(
        &self,
        layer: &Layer,
        state: &DeepSeekV41State,
        flows: &mut [Flow],
    ) -> Result<Vec<Option<EngramTrace>>, OracleError> {
        let (settings, hash, table, module) = match (&self.config.engram, &self.hash, &layer.engram)
        {
            (Some(settings), Some(hash), Some((table, module))) => (settings, hash, *table, module),
            _ => return Ok(vec![None; flows.len()]),
        };
        let mut traces = Vec::with_capacity(flows.len());
        for (index, flow) in flows.iter_mut().enumerate() {
            let rows = hash.rows(table, &state.classes[..=state.position + index]);
            let looked_up =
                match loading::read_engram_rows(&self.checkpoint, settings, table, &rows) {
                    Ok(values) => values,
                    Err(error) => return Err(error),
                };
            let (gates, streams) = module.apply(&flow.streams, &looked_up, self.mode);
            flow.streams = streams;
            traces.push(Some(EngramTrace { rows, gates }));
        }
        Ok(traces)
    }

    /// `MoE.forward`: routed experts are added in ascending order of their
    /// id, the shared expert last.
    fn run_moe(&self, index: usize, x: &[f32]) -> Result<MoeTrace, OracleError> {
        let layer = &self.layers[index];
        let route = layer.router.route(x);
        let mut chosen: Vec<(usize, f32)> = route
            .ids
            .iter()
            .copied()
            .zip(route.weights.iter().copied())
            .collect();
        chosen.sort_unstable_by_key(|(id, _)| *id);
        let mut total = vec![0.0_f32; x.len()];
        let mut clamped_values = 0;
        let mut add = |expert: &Expert, weight: Option<f32>| {
            let (output, clamped) = expert.forward(x, weight, self.mode);
            for (total, value) in total.iter_mut().zip(output) {
                *total += value;
            }
            clamped_values += clamped;
        };
        for (id, weight) in chosen {
            let prefix = format!("layers.{index}.ffn.experts.{id}.");
            match loading::load_expert(&self.checkpoint, &self.config, &prefix, QuantFormat::Fp4) {
                Ok(expert) => add(&expert, Some(weight)),
                Err(error) => return Err(error),
            }
        }
        add(&layer.shared_expert, None);
        Ok(MoeTrace {
            expert_ids: route.ids,
            expert_weights: route.weights,
            clamped_values,
            output: total
                .into_iter()
                .map(|value| super::math::stored(self.mode, value))
                .collect(),
        })
    }
}

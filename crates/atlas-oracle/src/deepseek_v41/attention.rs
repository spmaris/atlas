//! `Attention` (model.py:614-791): one set of queries over the layer's own
//! window rows and the shared compressed rows, with a sink.
use crate::config::NumericsMode;

use super::compressor::{Compressor, GroupTail};
use super::indexer::{Indexer, Selection};
use super::math::{Rotary, dot, rms_norm, stored};
use super::matrix::{DenseMatrix, QuantMatrix};
use super::quantisers::{COMPRESSED_ROW_GROUP, Fp4Scale, fake_quantise_fp4, fake_quantise_fp8};
use super::roles::LayerRole;
use super::trace::{AttentionTrace, CompressedTrace};

/// Keys visited per step by `sparse_attn_kernel`.
const ATTENTION_BLOCK: usize = 64;
/// Start of the running score maximum in the kernel.
const LOWEST_SCORE: f32 = -1e30;

#[derive(Debug, Clone)]
pub struct Attention {
    pub role: LayerRole,
    pub head_dim: usize,
    pub window: usize,
    pub groups: usize,
    pub norm_eps: f32,
    pub sink: Vec<f32>,
    pub wq_a: QuantMatrix,
    pub q_norm: Vec<f32>,
    pub wq_b: QuantMatrix,
    pub wkv: QuantMatrix,
    pub kv_norm: Vec<f32>,
    /// `[groups * rank, heads * head_dim / groups]`, used as plain numbers.
    pub wo_a: DenseMatrix,
    pub wo_b: QuantMatrix,
    pub rotary: Rotary,
    pub compressor: Option<Compressor>,
    pub indexer: Option<Indexer>,
}

/// What one layer keeps between calls. Only sources fill the compressed part.
#[derive(Debug, Clone)]
pub struct LayerMemory {
    /// Slot `position % window`.
    ring: Vec<Option<Vec<f32>>>,
    rows: Vec<Vec<f32>>,
    index_keys: Vec<Vec<f32>>,
    tail: GroupTail,
}

impl LayerMemory {
    pub fn new(window: usize) -> Self {
        Self {
            ring: vec![None; window],
            rows: Vec::new(),
            index_keys: Vec::new(),
            tail: GroupTail::default(),
        }
    }

    pub fn compressed_len(&self) -> usize {
        self.rows.len()
    }

    /// Tokens waiting in an incomplete group.
    pub fn waiting(&self) -> usize {
        self.tail.len()
    }
}

/// What the latest index source and the candidate source left for the layers
/// below, per position of the running call.
#[derive(Debug, Clone, Default)]
pub struct Published {
    rows: Vec<Vec<usize>>,
    candidates: Vec<Vec<bool>>,
}

/// `sparse_attn_kernel` for one head: the rows are keys and values at once.
/// The shares are rounded to BF16 before they weigh the values, but not in
/// the sum that divides them.
pub fn sink_attention(
    query: &[f32],
    rows: &[&[f32]],
    sink: f32,
    scale: f32,
    mode: NumericsMode,
) -> Vec<f32> {
    let mut top = LOWEST_SCORE;
    let mut share_sum = 0.0_f32;
    let mut output = vec![0.0_f32; query.len()];
    for block in rows.chunks(ATTENTION_BLOCK) {
        let scores: Vec<f32> = block.iter().map(|row| dot(query, row) * scale).collect();
        let previous = top;
        top = scores.iter().fold(top, |top, score| top.max(*score));
        let rescale = (previous - top).exp();
        for value in output.iter_mut() {
            *value *= rescale;
        }
        let mut block_sum = 0.0_f32;
        for (row, score) in block.iter().zip(&scores) {
            let share = (score - top).exp();
            block_sum += share;
            let share = stored(mode, share);
            for (value, x) in output.iter_mut().zip(row.iter()) {
                *value += share * x;
            }
        }
        share_sum = share_sum * rescale + block_sum;
    }
    share_sum += (sink - top).exp();
    output
        .into_iter()
        .map(|value| stored(mode, value / share_sum))
        .collect()
}

impl Attention {
    /// Runs the layer on `xs`, the positions from `start` on: the whole first
    /// chunk when `start` is 0, else a single position.
    pub fn forward(
        &self,
        layer: usize,
        xs: &[Vec<f32>],
        start: usize,
        memories: &mut [LayerMemory],
        published: &mut Published,
        mode: NumericsMode,
    ) -> Vec<AttentionTrace> {
        let latents: Vec<Vec<f32>> = xs
            .iter()
            .map(|x| {
                let projected = self.wq_a.product(x, mode);
                rms_norm(&projected, &self.q_norm, self.norm_eps, mode)
            })
            .collect();
        let window_rows: Vec<Vec<f32>> = xs
            .iter()
            .enumerate()
            .map(|(index, x)| self.window_row(x, start + index, mode))
            .collect();
        let windows = self.windows(&window_rows, start, &mut memories[layer]);
        let (compressed, selections) = match self.role {
            LayerRole::WindowOnly => (Vec::new(), Vec::new()),
            LayerRole::Compressed {
                ratio, kv_source, ..
            } => {
                let compressed = self.append_rows(xs, start, ratio, &mut memories[layer], mode);
                let keys = &memories[kv_source].index_keys;
                let selections = self.select(xs, &latents, start, ratio, keys, published, mode);
                (compressed, selections)
            }
        };
        let mut compressed = compressed.into_iter();
        let mut selections = selections.into_iter();
        let mut traces = Vec::with_capacity(xs.len());
        for (index, (latent, window)) in latents.iter().zip(&windows).enumerate() {
            let position = start + index;
            let mut rows: Vec<&[f32]> = window.iter().map(Vec::as_slice).collect();
            let mut completed = None;
            let mut compressed_rows = None;
            if let LayerRole::Compressed {
                ratio, kv_source, ..
            } = self.role
            {
                let chosen = published.rows[index].clone();
                rows.extend(
                    chosen
                        .iter()
                        .map(|row| memories[kv_source].rows[*row].as_slice()),
                );
                compressed_rows = Some(chosen);
                if (position + 1).is_multiple_of(ratio) {
                    completed = compressed.next();
                }
            }
            traces.push(AttentionTrace {
                window_row: window_rows[index].clone(),
                window_len: window.len(),
                compressed: completed,
                compressed_rows,
                selection: selections.next(),
                output: self.attend(latent, &rows, position, mode),
            });
        }
        traces
    }

    /// `_window_kv`: the whole row is quantised, rotated tail included.
    fn window_row(&self, x: &[f32], position: usize, mode: NumericsMode) -> Vec<f32> {
        let projected = self.wkv.product(x, mode);
        let mut row = rms_norm(&projected, &self.kv_norm, self.norm_eps, mode);
        self.rotary.rotate(&mut row, position, false, mode);
        fake_quantise_fp8(&mut row, mode);
        row
    }

    /// The window rows each query sees, oldest first, and the ring update.
    fn windows(
        &self,
        new_rows: &[Vec<f32>],
        start: usize,
        memory: &mut LayerMemory,
    ) -> Vec<Vec<Vec<f32>>> {
        if start == 0 {
            // The first chunk attends over itself and only seeds the ring.
            for (position, row) in new_rows.iter().enumerate() {
                memory.ring[position % self.window] = Some(row.clone());
            }
            return (0..new_rows.len())
                .map(|end| new_rows[(end + 1).saturating_sub(self.window)..=end].to_vec())
                .collect();
        }
        new_rows
            .iter()
            .enumerate()
            .map(|(index, row)| {
                let position = start + index;
                memory.ring[position % self.window] = Some(row.clone());
                (1..=self.window)
                    .filter_map(|age| memory.ring[(position + age) % self.window].clone())
                    .collect()
            })
            .collect()
    }

    /// `_compress_kv` up to the cache write, in a source layer: the index key
    /// comes from the latent before the row itself is rotated and quantised.
    fn append_rows(
        &self,
        xs: &[Vec<f32>],
        start: usize,
        ratio: usize,
        memory: &mut LayerMemory,
        mode: NumericsMode,
    ) -> Vec<CompressedTrace> {
        let compressor = match &self.compressor {
            Some(compressor) => compressor,
            None => return Vec::new(),
        };
        let latents: Vec<Vec<f32>> = if start == 0 {
            compressor.compress_chunk(xs, &mut memory.tail, mode)
        } else {
            xs.iter()
                .filter_map(|x| compressor.compress_step(x, &mut memory.tail, mode))
                .collect()
        };
        let mut traces = Vec::with_capacity(latents.len());
        for latent in latents {
            // A row stands at the first token of its group.
            let position = memory.rows.len() * ratio;
            let index_key = match self.indexer.as_ref().and_then(|own| own.key.as_ref()) {
                Some(projection) => projection.key(&latent, &self.rotary, position, mode),
                None => Vec::new(),
            };
            let mut row = latent;
            self.rotary.rotate(&mut row, position, false, mode);
            fake_quantise_fp4(&mut row, COMPRESSED_ROW_GROUP, Fp4Scale::E4m3, mode);
            memory.index_keys.push(index_key.clone());
            memory.rows.push(row.clone());
            traces.push(CompressedTrace { row, index_key });
        }
        traces
    }

    /// `_compress_topk_idxs`: an index source publishes new selections, other
    /// layers leave the published ones alone.
    #[allow(
        clippy::too_many_arguments,
        reason = "one call site; the arguments are the inputs of the reference step"
    )]
    fn select(
        &self,
        xs: &[Vec<f32>],
        latents: &[Vec<f32>],
        start: usize,
        ratio: usize,
        keys: &[Vec<f32>],
        published: &mut Published,
        mode: NumericsMode,
    ) -> Vec<Selection> {
        let indexer = match &self.indexer {
            Some(indexer) => indexer,
            None => return Vec::new(),
        };
        let selections: Vec<Selection> = xs
            .iter()
            .zip(latents)
            .enumerate()
            .map(|(index, (x, latent))| {
                let position = start + index;
                // In a first chunk `keys` also holds rows this query must not
                // see yet; `select` cuts them.
                let scores = indexer.scores(x, latent, keys, &self.rotary, position, mode);
                let mask = published.candidates.get(index).map(Vec::as_slice);
                indexer.select(scores, (position + 1) / ratio, mask)
            })
            .collect();
        published.rows = selections.iter().map(|one| one.rows.clone()).collect();
        if selections.iter().any(|one| one.candidates.is_some()) {
            published.candidates = selections
                .iter()
                .map(|one| one.candidates.clone().unwrap_or_default())
                .collect();
        }
        selections
    }

    /// Queries, sink attention and the grouped low-rank output projection.
    fn attend(
        &self,
        latent: &[f32],
        rows: &[&[f32]],
        position: usize,
        mode: NumericsMode,
    ) -> Vec<f32> {
        let scale = (self.head_dim as f64).powf(-0.5) as f32;
        let mut query = self.wq_b.product(latent, mode);
        let mut heads = Vec::with_capacity(query.len());
        for (head, sink) in query.chunks_mut(self.head_dim).zip(&self.sink) {
            self.rotary.rotate(head, position, false, mode);
            let mut output = sink_attention(head, rows, *sink, scale, mode);
            self.rotary.rotate(&mut output, position, true, mode);
            heads.extend(output);
        }
        fake_quantise_fp8(&mut heads, mode);
        let group_width = heads.len() / self.groups;
        let rank = self.wo_a.values.len() / self.wo_a.inp / self.groups;
        let mut inner = Vec::with_capacity(self.groups * rank);
        for (group, values) in heads.chunks(group_width).enumerate() {
            for row in 0..rank {
                let weights = self.wo_a.row(group * rank + row);
                inner.push(stored(mode, dot(weights, values)));
            }
        }
        self.wo_b.product(&inner, mode)
    }
}

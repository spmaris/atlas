//! Every intermediate value of one position, for comparison with another
//! implementation.
use super::indexer::Selection;

#[derive(Debug, Clone, PartialEq)]
pub struct PositionTrace {
    pub layers: Vec<LayerTrace>,
    /// Collapsed and normalised state in front of the output head.
    pub hidden: Vec<f32>,
    pub logits: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LayerTrace {
    pub engram: Option<EngramTrace>,
    /// All streams at the layer input, after Engram.
    pub input: Vec<f32>,
    /// Collapsed and normalised input of the attention.
    pub attention_input: Vec<f32>,
    pub attention: AttentionTrace,
    /// All streams between attention and experts.
    pub middle: Vec<f32>,
    /// Collapsed and normalised input of the experts.
    pub moe_input: Vec<f32>,
    pub moe: MoeTrace,
    pub output: Vec<f32>,
    /// The mix handed to the next layer, or to the output head.
    pub pre_mix: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EngramTrace {
    pub rows: Vec<u64>,
    pub gates: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AttentionTrace {
    /// This position's window row.
    pub window_row: Vec<f32>,
    /// How many window rows the query attends to.
    pub window_len: usize,
    /// The compressed row and index key of the group this position completes,
    /// in source layers.
    pub compressed: Option<CompressedTrace>,
    /// Compressed rows attended to; `None` in window-only layers.
    pub compressed_rows: Option<Vec<usize>>,
    /// The layer's own selection, in index source layers.
    pub selection: Option<Selection>,
    pub output: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CompressedTrace {
    pub row: Vec<f32>,
    pub index_key: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MoeTrace {
    /// Descending by biased score.
    pub expert_ids: Vec<usize>,
    pub expert_weights: Vec<f32>,
    /// Gate and up values cut by the SwiGLU limit, over all experts used.
    pub clamped_values: usize,
    pub output: Vec<f32>,
}

use std::collections::BTreeMap;

use atlas_backend::DeviceAllocation;

/// Free device buffers by byte length, reused across operations and tokens.
pub(super) struct Scratch<A> {
    pub(super) free: BTreeMap<u64, Vec<A>>,
}

impl<A> Default for Scratch<A> {
    fn default() -> Self {
        Self {
            free: BTreeMap::new(),
        }
    }
}

impl<A: DeviceAllocation> Scratch<A> {
    /// Keeps a released-or-live buffer for reuse; a released one is dropped.
    pub(super) fn put(&mut self, a: A) {
        if !a.is_released() {
            self.free.entry(a.byte_len()).or_default().push(a);
        }
    }
}

/// State one operation carries from token to token.
pub(super) enum LayerState<A> {
    None,
    TokenMix {
        conv: A,
        recurrent: A,
    },
    /// `index` is empty without an indexer (layout: `GroupedIndexer::state_elements`).
    Attention {
        keys: A,
        values: A,
        index: Vec<A>,
    },
    Ngram {
        history: A,
        ids: Vec<u32>,
        multipliers: Vec<i64>,
        head_sizes: Vec<i64>,
        head_offsets: Vec<i64>,
    },
}

/// Per-sequence state of a Qwen4 plan: recurrent states, KV caches and n-gram
/// histories, indexed by operation. After an error the state is undefined and
/// must be discarded.
pub struct Qwen4State<A> {
    pub(super) capacity: u64,
    pub(super) position: u64,
    pub(super) layers: Vec<LayerState<A>>,
    pub(super) scratch: Scratch<A>,
}

impl<A: DeviceAllocation> Qwen4State<A> {
    #[must_use]
    pub const fn position(&self) -> u64 {
        self.position
    }

    #[must_use]
    pub const fn context_capacity(&self) -> u64 {
        self.capacity
    }

    /// Device bytes held by the sequence state, scratch included.
    #[must_use]
    pub fn state_bytes(&self) -> u64 {
        let mut total = 0_u64;
        for layer in &self.layers {
            total += match layer {
                LayerState::None => 0,
                LayerState::TokenMix { conv, recurrent } => conv.byte_len() + recurrent.byte_len(),
                LayerState::Attention {
                    keys,
                    values,
                    index,
                } => {
                    let indexer: u64 = index.iter().map(DeviceAllocation::byte_len).sum();
                    keys.byte_len() + values.byte_len() + indexer
                }
                LayerState::Ngram { history, .. } => history.byte_len(),
            };
        }
        for (len, list) in &self.scratch.free {
            total += len * list.len() as u64;
        }
        total
    }

    pub(super) fn into_allocations(self) -> Vec<A> {
        let mut all = Vec::new();
        for layer in self.layers {
            match layer {
                LayerState::None => {}
                LayerState::TokenMix { conv, recurrent } => all.extend([conv, recurrent]),
                LayerState::Attention {
                    keys,
                    values,
                    index,
                } => {
                    all.extend([keys, values]);
                    all.extend(index);
                }
                LayerState::Ngram { history, .. } => all.push(history),
            }
        }
        for (_, list) in self.scratch.free {
            all.extend(list);
        }
        all
    }
}

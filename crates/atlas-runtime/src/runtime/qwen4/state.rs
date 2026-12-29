use std::collections::BTreeMap;

use atlas_backend::{DeviceAllocation, PackedExpertTable};

use super::host_reservation::RowsSource;
use crate::runtime::forward::RowsPlace;

/// Free device buffers by byte length, reused across operations and tokens.
pub(super) struct Scratch<A> {
    pub(super) free: BTreeMap<u64, Vec<A>>,
    /// Device expert tables by sparse-experts operation, with the device
    /// store generation each was built at; `None` means the operation does
    /// not route on the device.
    pub(super) tables: BTreeMap<usize, (Option<PackedExpertTable<A>>, u64)>,
    /// Every row's router logits, left on the device by the routing
    /// operation for `qwen4_rows_experts`: (buffer, logits per row).
    pub(super) routed: Option<(A, usize)>,
    /// The routing operation launched nothing and left the whole step, router
    /// and shared expert included, to `qwen4_rows_experts`.
    pub(super) deferred: bool,
    /// The host bytes a prompt chunk joins a batch of embedding rows in.
    pub(super) embedding_batch: Vec<u8>,
    /// How many sequences use the pool, and the rows each has room for; both
    /// zero in a pool that joins no rows.
    pub(super) streams: u64,
    pub(super) context: u64,
}

impl<A> Default for Scratch<A> {
    fn default() -> Self {
        Self {
            free: BTreeMap::new(),
            tables: BTreeMap::new(),
            routed: None,
            deferred: false,
            embedding_batch: Vec::new(),
            streams: 0,
            context: 0,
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

    /// Device bytes the pool, the expert tables and pending logits hold.
    pub(super) fn bytes(&self) -> u64 {
        let free: u64 = self
            .free
            .iter()
            .map(|(len, list)| len * list.len() as u64)
            .sum();
        let tables: u64 = self
            .tables
            .values()
            .filter_map(|(table, _)| table.as_ref())
            .map(|table| table.allocation.byte_len())
            .sum();
        free + tables + self.routed.as_ref().map_or(0, |(a, _)| a.byte_len())
    }

    /// Every device allocation the scratch holds, for release.
    pub(super) fn into_allocations(self) -> impl Iterator<Item = A> {
        let tables = self
            .tables
            .into_values()
            .filter_map(|(table, _)| table.map(|table| table.allocation));
        self.free
            .into_values()
            .flatten()
            .chain(tables)
            .chain(self.routed.map(|(a, _)| a))
    }
}

/// State one operation carries from token to token.
pub(super) enum LayerState<A> {
    None,
    TokenMix {
        conv: A,
        recurrent: A,
    },
    /// `index` is empty without an indexer (layout: `GroupedIndexer::state_bytes`).
    Attention {
        keys: A,
        values: A,
        /// Where `keys` and `values` are; `index` is always on the device.
        place: RowsPlace,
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
    pub(super) rows_source: RowsSource,
    pub(super) capacity: u64,
    pub(super) position: u64,
    /// The rows the draft head has read, when the state carries its layer.
    pub(super) draft_position: Option<u64>,
    pub(super) layers: Vec<LayerState<A>>,
    pub(super) scratch: Scratch<A>,
}

impl<A: DeviceAllocation> Qwen4State<A> {
    #[must_use]
    pub const fn position(&self) -> u64 {
        self.position
    }

    /// The rows the draft head has read; `None` when the state was made
    /// without drafting.
    #[must_use]
    pub const fn draft_position(&self) -> Option<u64> {
        self.draft_position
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
                    place,
                    index,
                } => {
                    let indexer: u64 = index.iter().map(DeviceAllocation::byte_len).sum();
                    let rows = match place {
                        RowsPlace::Device => keys.byte_len() + values.byte_len(),
                        RowsPlace::HostMemory => 0,
                    };
                    rows + indexer
                }
                LayerState::Ngram { history, .. } => history.byte_len(),
            };
        }
        total + self.scratch.bytes()
    }

    /// Pinned host bytes of the allocations the sequence state holds: the keys
    /// and values of the attention layers that keep them there. Rows lent by a
    /// reservation are counted whole, however few the state's capacity is.
    #[must_use]
    pub fn host_row_bytes(&self) -> u64 {
        let rows = self.layers.iter().map(|layer| match layer {
            LayerState::Attention {
                keys,
                values,
                place: RowsPlace::HostMemory,
                ..
            } => keys.byte_len() + values.byte_len(),
            _ => 0,
        });
        rows.sum()
    }

    pub(crate) fn into_allocations(self) -> Vec<A> {
        let mut all = Vec::new();
        for layer in self.layers {
            match layer {
                LayerState::None => {}
                LayerState::TokenMix { conv, recurrent } => all.extend([conv, recurrent]),
                LayerState::Attention {
                    keys,
                    values,
                    index,
                    ..
                } => {
                    all.extend([keys, values]);
                    all.extend(index);
                }
                LayerState::Ngram { history, .. } => all.push(history),
            }
        }
        all.extend(self.scratch.into_allocations());
        all
    }
}

//! What the layers of one position chose among the compressed rows. Several
//! positions are in flight during a prompt, each at its own layer, so this
//! state belongs to the position and travels with it, not to the runtime.

use std::collections::BTreeMap;

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct PositionSelections {
    layers: BTreeMap<u32, LayerSelection>,
}

/// The choice of one layer that owns an indexer.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct LayerSelection {
    /// The compressed rows attended to, ascending.
    pub rows: Vec<u32>,
    /// For a layer that produces candidates: whether each visible row is one.
    pub candidates: Option<Vec<bool>>,
}

impl PositionSelections {
    #[must_use]
    pub fn layer(&self, layer: u32) -> Option<&LayerSelection> {
        self.layers.get(&layer)
    }

    pub(crate) fn insert(&mut self, layer: u32, selection: LayerSelection) {
        self.layers.insert(layer, selection);
    }
}

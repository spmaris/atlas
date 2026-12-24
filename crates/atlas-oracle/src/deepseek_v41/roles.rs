//! The role each layer takes from the source lists of the config
//! (model.py:654-662).
use super::config::{DeepSeekV41Config, invalid};
use crate::error::OracleError;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CandidateRole {
    /// Selects among all visible rows and leaves no mask behind.
    None,
    /// Selects among all visible rows and publishes the candidate blocks.
    Produce,
    /// Selects inside the published candidate blocks.
    Restrict,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SelectionRole {
    Own(CandidateRole),
    /// Reuses the rows chosen by this earlier layer.
    Shared(usize),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerRole {
    WindowOnly,
    Compressed {
        ratio: usize,
        /// The layer whose compressed rows and index keys are read; the layer
        /// itself when it is a source.
        kv_source: usize,
        selection: SelectionRole,
    },
}

impl DeepSeekV41Config {
    /// One role per backbone layer. The reference keeps one shared slot each
    /// for rows, keys, selection and candidates, written by sources as the
    /// layers run, so a reader sees the last source before it.
    pub fn layer_roles(&self) -> Result<Vec<LayerRole>, OracleError> {
        if self.compress_ratios.len() < self.n_layers {
            return Err(invalid("compress_ratios", "has fewer entries than layers"));
        }
        let mut roles = Vec::with_capacity(self.n_layers);
        let mut kv_source: Option<usize> = None;
        let mut selection_source: Option<usize> = None;
        for layer in 0..self.n_layers {
            let ratio = self.compress_ratios[layer];
            let owns_kv = self.kv_source_layers.contains(&layer);
            let owns_selection = self.index_source_layers.contains(&layer);
            if ratio == 0 {
                if owns_kv || owns_selection {
                    return Err(invalid("kv_source_layers", "names a window-only layer"));
                }
                roles.push(LayerRole::WindowOnly);
                continue;
            }
            if owns_kv && !owns_selection {
                return Err(invalid("index_source_layers", "misses a KV source layer"));
            }
            if owns_kv {
                kv_source = Some(layer);
            }
            if owns_selection {
                selection_source = Some(layer);
            }
            let (kv_source, selection_source) = match (kv_source, selection_source) {
                (Some(kv), Some(selection)) if self.compress_ratios[kv] == ratio => (kv, selection),
                _ => {
                    return Err(invalid(
                        "kv_source_layers",
                        "a compressed layer has no earlier source of its ratio",
                    ));
                }
            };
            let selection = if owns_selection {
                SelectionRole::Own(match &self.candidates {
                    Some(candidates) if candidates.source_layer == layer => CandidateRole::Produce,
                    Some(candidates) if candidates.source_layer < layer => {
                        if kv_source > candidates.source_layer {
                            return Err(invalid(
                                "candidate_source_layer",
                                "is followed by another KV source",
                            ));
                        }
                        CandidateRole::Restrict
                    }
                    _ => CandidateRole::None,
                })
            } else {
                SelectionRole::Shared(selection_source)
            };
            roles.push(LayerRole::Compressed {
                ratio,
                kv_source,
                selection,
            });
        }
        if let Some(candidates) = &self.candidates
            && !self.index_source_layers.contains(&candidates.source_layer)
        {
            return Err(invalid("candidate_source_layer", "is not an index source"));
        }
        Ok(roles)
    }
}

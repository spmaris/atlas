use atlas_core::{TensorRole, WeightGroupKind};

use super::Declaration;
use crate::{Qwen4Config, Qwen4ExpertFormat, Qwen4LayerKind, names::DRAFT_PREFIX};

impl Declaration {
    /// The draft head: the input fusion, one indexed-attention decoder layer
    /// numbered after the trunk, and a stream collapse. Its matrices and
    /// experts are always BF16.
    pub(super) fn declare_draft(&mut self, config: &Qwen4Config) {
        let hidden = u64::from(config.hidden_size());
        let width = u64::from(config.hyper_connection_streams()) * hidden;
        let members = vec![
            self.bf16(
                format!("{DRAFT_PREFIX}pre_fc_norm_embedding.weight"),
                &[hidden],
                TensorRole::DraftEmbeddingNormalization,
            ),
            self.bf16(
                format!("{DRAFT_PREFIX}pre_fc_norm_hidden.weight"),
                &[width],
                TensorRole::DraftHiddenNormalization,
            ),
            self.bf16(
                format!("{DRAFT_PREFIX}fc_embedding.weight"),
                &[hidden, hidden],
                TensorRole::DraftEmbeddingProjection,
            ),
            self.bf16(
                format!("{DRAFT_PREFIX}fc_hidden.weight"),
                &[hidden, hidden],
                TensorRole::DraftHiddenProjection,
            ),
        ];
        self.group(WeightGroupKind::DraftInput, members);
        self.declare_layer(
            config,
            &format!("{DRAFT_PREFIX}layers.0."),
            config.layers(),
            Qwen4LayerKind::IndexedAttention,
            None,
            Qwen4ExpertFormat::Bf16,
        );
        let mixer = self.hyper_connection(
            config,
            &format!("{DRAFT_PREFIX}hyper_connection_mixer."),
            false,
        );
        self.group(WeightGroupKind::DraftCollapse, mixer);
    }
}

//! Where the embedding lookup reads its weights from.
//!
//! One token uses one row of the embedding table, so keeping the whole table
//! on the host and the device wastes most of its bytes. Under
//! `EmbeddingSource::CheckpointRow` the table's weight group is never loaded:
//! each token's row is read from the checkpoint and uploaded to one small
//! device buffer that the unchanged embedding kernel reads as a one-row table.

use super::*;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum EmbeddingSource {
    #[default]
    DeviceTable,
    CheckpointRow,
}

pub(super) struct EmbeddingState<A> {
    pub(super) source: EmbeddingSource,
    pub(super) skipped_group: Option<WeightGroupId>,
    pub(super) row: Option<A>,
}

impl<A> EmbeddingState<A> {
    pub(super) fn new() -> Self {
        Self {
            source: EmbeddingSource::DeviceTable,
            skipped_group: None,
            row: None,
        }
    }

    pub(super) fn active_row(&self) -> Option<&A> {
        match self.source {
            EmbeddingSource::CheckpointRow => self.row.as_ref(),
            EmbeddingSource::DeviceTable => None,
        }
    }

    pub(super) fn retain_loaded(&self, actions: Vec<SchedulerAction>) -> Vec<SchedulerAction> {
        let Some(skipped) = self.skipped_group else {
            return actions;
        };
        actions
            .into_iter()
            .filter(|action| {
                !matches!(
                    action,
                    SchedulerAction::EnsureHost { group, .. }
                        | SchedulerAction::EnsureDevice { group, .. } if *group == skipped
                )
            })
            .collect()
    }
}

impl<B: DeviceMemoryBackend> Runtime<B> {
    /// Chooses where embedding lookups read their weights from. Call it before
    /// the first token and before any required-weight preload: a table that is
    /// already resident stays resident.
    #[must_use]
    pub fn with_embedding_source(mut self, source: EmbeddingSource) -> Self {
        self.embedding.source = source;
        self.embedding.skipped_group = match source {
            EmbeddingSource::DeviceTable => None,
            EmbeddingSource::CheckpointRow => self
                .plan
                .operations()
                .iter()
                .find(|operation| operation.kind() == &OperationKind::Embedding)
                .and_then(|operation| operation.required_weight_groups().next()),
        };
        self
    }

    #[must_use]
    pub const fn embedding_source(&self) -> EmbeddingSource {
        self.embedding.source
    }

    pub(super) fn release_embedding_row_at_shutdown(&mut self) {
        if let Some(mut allocation) = self.embedding.row.take()
            && let Err(error) = self
                .device_memory
                .release_device_allocation(&mut allocation)
        {
            tracing::error!(
                error = %error,
                "runtime shutdown could not confirm release of the embedding row buffer"
            );
        }
    }
}

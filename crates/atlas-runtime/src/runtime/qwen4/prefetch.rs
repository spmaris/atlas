use atlas_backend::ModelBackend;
use atlas_core::{OperationKind, TokenId};

use super::state::{LayerState, Qwen4State};
use crate::Runtime;

impl<B: ModelBackend> Runtime<B> {
    /// Starts the checkpoint reads the next `qwen4_walk` of `token` at this
    /// state will need (its embedding row and n-gram rows), so they land
    /// while the host does other work. Best effort: nothing in the state
    /// changes, and a read that cannot be described is left to the walk.
    pub(crate) fn prefetch_qwen4_token(
        &mut self,
        state: &Qwen4State<B::Allocation>,
        token: TokenId,
    ) {
        let plan = std::sync::Arc::clone(&self.plan);
        let operations = plan.walk_operations();
        let embedding = operations
            .iter()
            .find(|operation| matches!(operation.kind(), OperationKind::Embedding))
            .and_then(|operation| operation.required_weight_groups().next());
        if let Some(group) = embedding
            && let Ok((job, tensor, _, _)) = self.embedding_job(group, token)
            && self
                .payloads
                .embedding_rows
                .get(tensor, token.value())
                .is_none()
        {
            self.payloads
                .reads
                .prefetch(&mut self.payloads.readers, vec![job]);
        }
        for (index, operation) in plan.operations().iter().enumerate() {
            let (OperationKind::NgramEmbedding { .. }, Some(ngram), Some(layer)) = (
                operation.kind(),
                operation.ngram_embedding(),
                state.layers.get(index),
            ) else {
                continue;
            };
            let LayerState::Ngram { ids, .. } = layer else {
                continue;
            };
            let mut next = ids.clone();
            next.push(token.value() as u32);
            if let Ok((jobs, _)) = self.ngram_jobs(index, ngram, layer, &next) {
                self.payloads
                    .reads
                    .prefetch(&mut self.payloads.readers, jobs);
            }
        }
    }
}

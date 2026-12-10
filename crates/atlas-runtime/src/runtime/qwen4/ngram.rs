use atlas_backend::{
    ModelBackend, NgramEmbeddingGeometry, NgramEmbeddingWeights, NgramHashTables, ngram_row_indices,
};
use atlas_core::{NgramEmbeddingPlan, TensorRole, WeightGroupId};

use super::kernels::{Kernels, Site, bk, step, undo, undo_bk, view, view_mut};
use super::state::LayerState;
use crate::{Runtime, RuntimeError};

impl<B: ModelBackend> Kernels<'_, B> {
    /// Adds the n-gram embedding of the token to every stream: the kernel
    /// result is a rounded add to `streams`, returned as a new bundle.
    pub(super) fn ngram(
        &mut self,
        group: WeightGroupId,
        plan: &NgramEmbeddingPlan,
        streams: &B::Allocation,
        rows: &B::Allocation,
        history: &mut B::Allocation,
    ) -> Result<B::Allocation, RuntimeError> {
        let key = step!(self.weight(group, TensorRole::NgramKeyProjectionWeight));
        let value = step!(self.weight(group, TensorRole::NgramValueProjectionWeight));
        let norm_key = step!(self.weight(group, TensorRole::NgramKeyNormalization));
        let norm_query = step!(self.weight(group, TensorRole::NgramQueryNormalization));
        let norm_conv = step!(self.weight(group, TensorRole::NgramConvNormalization));
        let conv = step!(self.weight(group, TensorRole::NgramConvWeight));
        let geometry = bk!(
            self,
            Site::Stream,
            NgramEmbeddingGeometry::new(
                u64::from(plan.streams()),
                plan.hidden_size(),
                plan.embed_dim(),
                u64::from(plan.conv_kernel()),
                u64::from(plan.dilation()),
                plan.epsilon(),
                self.precision,
                key.dtype,
            )
        );
        let features = plan.stream_features();
        let mut embedding = step!(self.take(Site::Stream, features * 4));
        let mut held = Vec::new();
        let weights = NgramEmbeddingWeights {
            key: key.view,
            value: value.view,
            norm_key: norm_key.view,
            norm_query: norm_query.view,
            norm_conv: norm_conv.view,
            conv: conv.view,
        };
        let sv = undo!(self, held + embedding, view(Site::Stream, self.op, streams));
        let rv = undo!(self, held + embedding, view(Site::Stream, self.op, rows));
        let hv = undo!(
            self,
            held + embedding,
            view_mut(Site::Stream, self.op, history)
        );
        let ov = undo!(
            self,
            held + embedding,
            view_mut(Site::Stream, self.op, &mut embedding)
        );
        undo_bk!(
            self,
            held + embedding,
            Site::Stream,
            self.memory
                .execute_ngram_embedding(sv, rv, weights, geometry, hv, ov)
        );
        let mut out = undo!(
            self,
            held + embedding,
            self.take(Site::Stream, features * 4)
        );
        let sv = undo!(
            self,
            held + embedding + out,
            view(Site::Stream, self.op, streams)
        );
        let ev = undo!(
            self,
            held + embedding + out,
            view(Site::Stream, self.op, &embedding)
        );
        let ov = undo!(
            self,
            held + embedding + out,
            view_mut(Site::Stream, self.op, &mut out)
        );
        undo_bk!(
            self,
            held + embedding + out,
            Site::Stream,
            self.memory
                .execute_rounded_add(sv, ev, features, self.precision, ov)
        );
        self.put(embedding);
        Ok(out)
    }
}

impl<B: ModelBackend> Runtime<B> {
    /// Table rows of the newest token (already pushed onto the layer's ids),
    /// read from the checkpoint and widened from bf16 to F32 little-endian
    /// bytes, concatenated in head order.
    pub(super) fn ngram_rows(
        &self,
        operation: usize,
        group: WeightGroupId,
        plan: &NgramEmbeddingPlan,
        layer: &LayerState<B::Allocation>,
    ) -> Result<Vec<u8>, RuntimeError> {
        let LayerState::Ngram {
            ids,
            multipliers,
            head_sizes,
            head_offsets,
            ..
        } = layer
        else {
            return Err(RuntimeError::ForwardContract);
        };
        let tables = NgramHashTables {
            multipliers,
            head_sizes,
            head_offsets,
            ngram_size: plan.ngram_size() as usize,
            eos_token: plan.eos_token(),
        };
        let rows = match ngram_row_indices(tables, ids) {
            Ok(value) => value,
            Err(error) => return Err(Site::Stream.err(operation, error)),
        };
        let row_bytes = plan.row_width() * 2;
        let mut out = Vec::new();
        for row in rows {
            let shard = (row / plan.shard_rows()) as usize;
            let Some(&tensor) = plan.tables().get(shard) else {
                return Err(RuntimeError::ForwardContract);
            };
            let Some(spec) = self.plan.tensor(tensor) else {
                return Err(RuntimeError::ForwardContract);
            };
            let table_bytes = spec.shape().iter().product::<u64>() * 2;
            let offset = (row % plan.shard_rows()) * row_bytes;
            let bytes = match self.payloads.checkpoint.read_tensor_range_exact(
                spec.name(),
                table_bytes,
                offset,
                row_bytes,
            ) {
                Ok(value) => value,
                Err(source) => {
                    return Err(RuntimeError::Checkpoint {
                        group,
                        tensor,
                        source,
                    });
                }
            };
            let (pairs, _) = bytes.as_chunks::<2>();
            for pair in pairs {
                let widened = u32::from(u16::from_le_bytes(*pair)) << 16;
                out.extend_from_slice(&f32::from_bits(widened).to_le_bytes());
            }
        }
        Ok(out)
    }
}

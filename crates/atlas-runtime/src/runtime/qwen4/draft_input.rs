use atlas_backend::{
    Bf16RoundingGeometry, DeviceAllocation, DeviceAllocationView, DeviceAllocationViewMut,
    ModelBackend,
};
use atlas_core::{ActivationPrecision, StoredDType, TensorRole, WeightGroupId};

use super::kernels::{Kernels, Site, keep, step, undo, undo_bk, view};
use crate::RuntimeError;

/// The draft input's normalization weights as F32 `1 + w` bytes: the
/// embedding's over the model width, the streams' over every stream in turn.
pub(crate) struct DraftNorms {
    pub(super) embedding: Vec<u8>,
    pub(super) hidden: Vec<u8>,
    pub(super) epsilon: f32,
}

impl<B: ModelBackend> Kernels<'_, B> {
    /// `rmsnorm(x) * (1 + w)` of the `hidden`-wide slices at `at` bytes of
    /// `input` and of `weights`, rounded to the activation precision.
    fn draft_norm(
        &mut self,
        input: &B::Allocation,
        weights: &B::Allocation,
        at: u64,
        hidden: u64,
        epsilon: f32,
    ) -> Result<B::Allocation, RuntimeError> {
        let bytes = hidden * 4;
        let mut out = step!(self.take(Site::Stream, bytes));
        let mut held = Vec::new();
        let xv = undo_bk!(
            self,
            held + out,
            Site::Stream,
            DeviceAllocationView::new(input, at, bytes)
        );
        let wv = undo_bk!(
            self,
            held + out,
            Site::Stream,
            DeviceAllocationView::new(weights, at, bytes)
        );
        let ov = undo_bk!(
            self,
            held + out,
            Site::Stream,
            DeviceAllocationViewMut::new(&mut out, 0, bytes)
        );
        undo_bk!(
            self,
            held + out,
            Site::Stream,
            self.memory
                .execute_rms_normalization(xv, wv, hidden, StoredDType::F32, epsilon, ov)
        );
        if self.precision == ActivationPrecision::Bf16 {
            let geometry = undo_bk!(
                self,
                held + out,
                Site::Stream,
                Bf16RoundingGeometry::new(hidden)
            );
            let span = undo_bk!(
                self,
                held + out,
                Site::Stream,
                DeviceAllocationViewMut::new(&mut out, 0, geometry.bytes())
            );
            undo_bk!(
                self,
                held + out,
                Site::Stream,
                self.memory.execute_bf16_rounding(span, geometry)
            );
        }
        Ok(out)
    }

    /// The draft head's input streams from the trunk's `kept` streams and the
    /// embedding `row` of the next token: `r(h_proj(hn_s) + e_proj(en))` for
    /// every stream `s`.
    pub(super) fn draft_input(
        &mut self,
        group: WeightGroupId,
        norms: &DraftNorms,
        kept: &B::Allocation,
        row: &[u8],
        hidden: u64,
        dtype: StoredDType,
    ) -> Result<B::Allocation, RuntimeError> {
        let width = hidden * 4;
        let streams = kept.byte_len() / width.max(1);
        if streams == 0 || streams * width != kept.byte_len() {
            return Err(RuntimeError::ForwardContract);
        }
        let e_proj = step!(self.weight(group, TensorRole::DraftEmbeddingProjection));
        let h_proj = step!(self.weight(group, TensorRole::DraftHiddenProjection));
        let mut held = Vec::new();
        keep!(self, held, self.embed(row, hidden, 1, dtype));
        keep!(self, held, self.upload(Site::Stream, &norms.embedding));
        keep!(self, held, self.upload(Site::Stream, &norms.hidden));
        keep!(
            self,
            held,
            self.draft_norm(&held[0], &held[1], 0, hidden, norms.epsilon)
        );
        keep!(self, held, self.lin(&held[3], &e_proj, 0, hidden, hidden));
        let mut out = undo!(self, held, self.take(Site::Stream, streams * width));
        for s in 0..streams {
            let normed = undo!(
                self,
                held + out,
                self.draft_norm(kept, &held[2], s * width, hidden, norms.epsilon)
            );
            let projected = undo!(
                self,
                held + out + normed,
                self.lin(&normed, &h_proj, 0, hidden, hidden)
            );
            self.put(normed);
            let pv = undo!(
                self,
                held + out + projected,
                view(Site::Stream, self.op, &projected)
            );
            let ev = undo!(
                self,
                held + out + projected,
                view(Site::Stream, self.op, &held[4])
            );
            let ov = undo_bk!(
                self,
                held + out + projected,
                Site::Stream,
                DeviceAllocationViewMut::new(&mut out, s * width, width)
            );
            undo_bk!(
                self,
                held + out + projected,
                Site::Stream,
                self.memory
                    .execute_rounded_add(pv, ev, hidden, self.precision, ov)
            );
            self.put(projected);
        }
        self.recycle(&mut held);
        Ok(out)
    }
}

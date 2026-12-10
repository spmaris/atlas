use atlas_backend::{DeviceAllocationView, ModelBackend, SequentialLinearSegment};
use atlas_core::StoredDType;

use super::kernels::{Kernels, Site, Weight, undo, undo_bk, view, view_mut};
use crate::RuntimeError;

impl<B: ModelBackend> Kernels<'_, B> {
    /// `lin(input, w, 0, rows, cols)` for each `(w, rows)` of `members`, which
    /// share `input`, in one backend call when they share a stored dtype. The outputs come
    /// back in member order; a failure returns every taken buffer to the pool.
    pub(super) fn lin_group(
        &mut self,
        input: &B::Allocation,
        members: &[(&Weight<'_, B::Allocation>, u64)],
        cols: u64,
    ) -> Result<Vec<B::Allocation>, RuntimeError> {
        let dtype = match members.first() {
            Some((w, _)) => w.dtype,
            None => return Err(RuntimeError::ForwardContract),
        };
        let element = match dtype {
            StoredDType::Bf16 => 2_u64,
            StoredDType::F32 => 4_u64,
            _ => return Err(RuntimeError::ForwardContract),
        };
        if members.iter().any(|(w, _)| w.dtype != dtype) {
            // The backend call takes one dtype: members of mixed dtypes launch one by one.
            let mut outs = Vec::with_capacity(members.len());
            for (w, rows) in members {
                match self.lin(input, w, 0, *rows, cols) {
                    Ok(a) => outs.push(a),
                    Err(e) => {
                        self.recycle(&mut outs);
                        return Err(e);
                    }
                }
            }
            return Ok(outs);
        }
        let mut outs = Vec::with_capacity(members.len());
        for (_, rows) in members {
            match self.take(Site::Linear, rows * 4) {
                Ok(a) => outs.push(a),
                Err(e) => {
                    self.recycle(&mut outs);
                    return Err(e);
                }
            }
        }
        match self.lin_group_call(input, members, cols, dtype, element, &mut outs) {
            Ok(()) => Ok(outs),
            Err(e) => {
                self.recycle(&mut outs);
                Err(e)
            }
        }
    }

    fn lin_group_call(
        &mut self,
        input: &B::Allocation,
        members: &[(&Weight<'_, B::Allocation>, u64)],
        cols: u64,
        dtype: StoredDType,
        element: u64,
        outs: &mut [B::Allocation],
    ) -> Result<(), RuntimeError> {
        let iv = match view(Site::Linear, self.op, input) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let mut segments = Vec::with_capacity(members.len());
        for ((w, rows), out) in members.iter().zip(outs.iter_mut()) {
            let weights = match DeviceAllocationView::new(
                w.view.allocation(),
                w.view.offset(),
                rows * cols * element,
            ) {
                Ok(v) => v,
                Err(e) => return Err(Site::Linear.err(self.op, e)),
            };
            let output = match view_mut(Site::Linear, self.op, out) {
                Ok(v) => v,
                Err(e) => return Err(e),
            };
            segments.push(SequentialLinearSegment {
                weights,
                output_features: *rows,
                output,
            });
        }
        match self.memory.execute_sequential_linear_group(
            iv,
            &mut segments,
            cols,
            dtype,
            self.precision,
        ) {
            Ok(()) => Ok(()),
            Err(e) => Err(Site::Linear.err(self.op, e)),
        }
    }

    /// The shared expert tail: `rounded_gated_add(base, lin(rounded_glu(gate, up), down), logit)`
    /// as one backend call.
    #[allow(
        clippy::too_many_arguments,
        reason = "the call is the operand buffers plus the geometry"
    )]
    pub(super) fn glu_linear_gated_add(
        &mut self,
        gate: &B::Allocation,
        up: &B::Allocation,
        down: &Weight<'_, B::Allocation>,
        base: &B::Allocation,
        logit: &B::Allocation,
        inter: u64,
        hidden: u64,
    ) -> Result<B::Allocation, RuntimeError> {
        let element = match down.dtype {
            StoredDType::Bf16 => 2_u64,
            StoredDType::F32 => 4_u64,
            _ => return Err(RuntimeError::ForwardContract),
        };
        let mut out = match self.take(Site::Expert, hidden * 4) {
            Ok(a) => a,
            Err(e) => return Err(e),
        };
        let mut held = Vec::new();
        let gv = undo!(self, held + out, view(Site::Expert, self.op, gate));
        let uv = undo!(self, held + out, view(Site::Expert, self.op, up));
        let wv = undo_bk!(
            self,
            held + out,
            Site::Expert,
            DeviceAllocationView::new(
                down.view.allocation(),
                down.view.offset(),
                hidden * inter * element
            )
        );
        let bv = undo!(self, held + out, view(Site::Expert, self.op, base));
        let lv = undo!(self, held + out, view(Site::Expert, self.op, logit));
        let ov = undo!(self, held + out, view_mut(Site::Expert, self.op, &mut out));
        undo_bk!(
            self,
            held + out,
            Site::Expert,
            self.memory.execute_glu_linear_gated_add(
                gv,
                uv,
                wv,
                inter,
                hidden,
                down.dtype,
                self.precision,
                bv,
                lv,
                ov
            )
        );
        Ok(out)
    }
}

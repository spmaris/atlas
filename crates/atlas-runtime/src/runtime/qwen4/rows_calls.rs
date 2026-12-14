//! Many independent calls of one elementwise, normalization or linear step in
//! one backend call each (`Qwen4RowsBackend`); every result is what its own
//! call would give.

use atlas_backend::{
    DeviceAllocation, DeviceAllocationView, ModelBackend, SequentialLinearSegment,
};
use atlas_core::StoredDType;

use super::kernels::{Kernels, Site, Weight, view, view_mut};
use crate::RuntimeError;

/// One linear of a batch: input, matrix and its first row.
pub(super) type Pair<'x, 'w, A> = (&'x A, &'x Weight<'w, A>, u64);

/// Bytes per stored weight of `w`, refusing I8 without row scales.
fn element<A: DeviceAllocation>(w: &Weight<'_, A>) -> Result<u64, RuntimeError> {
    match w.dtype {
        StoredDType::Bf16 => Ok(2),
        StoredDType::F32 => Ok(4),
        StoredDType::I8 if w.scales.is_some() => Ok(1),
        _ => Err(RuntimeError::ForwardContract),
    }
}

impl<B: ModelBackend> Kernels<'_, B> {
    /// `count` fresh buffers of `bytes`; none are left held on failure.
    pub(super) fn take_n(
        &mut self,
        site: Site,
        bytes: u64,
        count: usize,
    ) -> Result<Vec<B::Allocation>, RuntimeError> {
        let mut outs = Vec::with_capacity(count);
        for _ in 0..count {
            match self.take(site, bytes) {
                Ok(a) => outs.push(a),
                Err(e) => {
                    self.recycle(&mut outs);
                    return Err(e);
                }
            }
        }
        Ok(outs)
    }

    /// Returns `outs` to the pool when `result` failed.
    fn settle(
        &mut self,
        result: Result<(), RuntimeError>,
        mut outs: Vec<B::Allocation>,
    ) -> Result<Vec<B::Allocation>, RuntimeError> {
        match result {
            Ok(()) => Ok(outs),
            Err(e) => {
                self.recycle(&mut outs);
                Err(e)
            }
        }
    }

    /// The draft input normalization `rmsnorm(x) * (1 + w)`, rounded to the
    /// activation precision, of every `(input, at, weights, at)` pair of
    /// `hidden`-wide slices, as one call.
    pub(super) fn rms_rows(
        &mut self,
        items: &[(&B::Allocation, u64, &B::Allocation, u64)],
        hidden: u64,
        epsilon: f32,
    ) -> Result<Vec<B::Allocation>, RuntimeError> {
        let mut outs = self.take_n(Site::Stream, hidden * 4, items.len())?;
        let result = self.rms_rows_call(items, hidden, epsilon, &mut outs);
        self.settle(result, outs)
    }

    fn rms_rows_call(
        &mut self,
        items: &[(&B::Allocation, u64, &B::Allocation, u64)],
        hidden: u64,
        epsilon: f32,
        outs: &mut [B::Allocation],
    ) -> Result<(), RuntimeError> {
        let bytes = hidden * 4;
        let op = self.op;
        let site = |e| Site::Stream.err(op, e);
        let mut inputs = Vec::with_capacity(items.len());
        let mut weights = Vec::with_capacity(items.len());
        for (x, x_at, w, w_at) in items {
            inputs.push(DeviceAllocationView::new(*x, *x_at, bytes).map_err(site)?);
            weights.push(DeviceAllocationView::new(*w, *w_at, bytes).map_err(site)?);
        }
        let mut outputs = Vec::with_capacity(outs.len());
        for out in outs.iter_mut() {
            outputs.push(view_mut(Site::Stream, self.op, out)?);
        }
        self.memory
            .execute_rms_normalization_rows(
                &inputs,
                &weights,
                hidden,
                StoredDType::F32,
                epsilon,
                self.precision,
                &mut outputs,
            )
            .map_err(|e| Site::Stream.err(self.op, e))
    }

    /// `lin(input, w, row0, rows, cols)` of every pair as one call when every
    /// matrix shares a stored type, else one call each.
    pub(super) fn lin_pairs(
        &mut self,
        pairs: &[Pair<'_, '_, B::Allocation>],
        rows: u64,
        cols: u64,
    ) -> Result<Vec<B::Allocation>, RuntimeError> {
        let Some(first) = pairs.first() else {
            return Ok(Vec::new());
        };
        if pairs.iter().any(|(_, w, _)| w.dtype != first.1.dtype) {
            let mut outs = Vec::with_capacity(pairs.len());
            for (input, w, row0) in pairs {
                match self.lin(input, w, *row0, rows, cols) {
                    Ok(a) => outs.push(a),
                    Err(e) => {
                        self.recycle(&mut outs);
                        return Err(e);
                    }
                }
            }
            return Ok(outs);
        }
        let mut outs = self.take_n(Site::Linear, rows * 4, pairs.len())?;
        let result = self.lin_pairs_call(pairs, rows, cols, &mut outs);
        self.settle(result, outs)
    }

    fn lin_pairs_call(
        &mut self,
        pairs: &[Pair<'_, '_, B::Allocation>],
        rows: u64,
        cols: u64,
        outs: &mut [B::Allocation],
    ) -> Result<(), RuntimeError> {
        let mut inputs = Vec::with_capacity(pairs.len());
        let mut segments = Vec::with_capacity(pairs.len());
        let mut dtype = StoredDType::F32;
        for ((input, w, row0), out) in pairs.iter().zip(outs.iter_mut()) {
            let element = element(w)?;
            dtype = w.dtype;
            inputs.push(view(Site::Linear, self.op, *input)?);
            let weights = DeviceAllocationView::new(
                w.view.allocation(),
                w.view.offset() + row0 * cols * element,
                rows * cols * element,
            )
            .map_err(|e| Site::Linear.err(self.op, e))?;
            let row_scales = w
                .row_scales(*row0, rows)
                .map_err(|e| Site::Linear.err(self.op, e))?;
            segments.push(SequentialLinearSegment {
                weights,
                row_scales,
                output_features: rows,
                output: view_mut(Site::Linear, self.op, out)?,
            });
        }
        self.memory
            .execute_sequential_linear_pairs(&inputs, &mut segments, cols, dtype, self.precision)
            .map_err(|e| Site::Linear.err(self.op, e))
    }

    /// `rounded_add(lefts[n], rights[n])` as one call, `per` results in turn
    /// in each of `lefts.len() / per` outputs.
    pub(super) fn add_rows(
        &mut self,
        lefts: &[&B::Allocation],
        rights: &[&B::Allocation],
        hidden: u64,
        per: usize,
    ) -> Result<Vec<B::Allocation>, RuntimeError> {
        if per == 0 || !lefts.len().is_multiple_of(per) {
            return Err(RuntimeError::ForwardContract);
        }
        let mut outs = self.take_n(Site::Stream, per as u64 * hidden * 4, lefts.len() / per)?;
        let result = self.binary_rows_call(false, lefts, rights, hidden, &mut outs);
        self.settle(result, outs)
    }

    /// `rounded_glu(gates[n], ups[n])` as one call.
    pub(super) fn glu_rows(
        &mut self,
        gates: &[&B::Allocation],
        ups: &[&B::Allocation],
        features: u64,
    ) -> Result<Vec<B::Allocation>, RuntimeError> {
        let mut outs = self.take_n(Site::Expert, features * 4, gates.len())?;
        let result = self.binary_rows_call(true, gates, ups, features, &mut outs);
        self.settle(result, outs)
    }

    fn binary_rows_call(
        &mut self,
        glu: bool,
        lefts: &[&B::Allocation],
        rights: &[&B::Allocation],
        features: u64,
        outs: &mut [B::Allocation],
    ) -> Result<(), RuntimeError> {
        let site = if glu { Site::Expert } else { Site::Stream };
        let mut a = Vec::with_capacity(lefts.len());
        let mut b = Vec::with_capacity(rights.len());
        for (left, right) in lefts.iter().zip(rights) {
            a.push(view(site, self.op, *left)?);
            b.push(view(site, self.op, *right)?);
        }
        let mut outputs = Vec::with_capacity(outs.len());
        for out in outs.iter_mut() {
            outputs.push(view_mut(site, self.op, out)?);
        }
        let result = if glu {
            self.memory
                .execute_rounded_glu_rows(&a, &b, features, self.precision, &mut outputs)
        } else {
            self.memory
                .execute_rounded_add_rows(&a, &b, features, self.precision, &mut outputs)
        };
        result.map_err(|e| site.err(self.op, e))
    }

    /// `rounded_weighted_accumulate` of the next `counts[r]` contributions and
    /// weights into `accumulators[r]`, in order, as one call.
    pub(super) fn accumulate_rows(
        &mut self,
        contributions: &[&B::Allocation],
        weights: &[f32],
        counts: &[usize],
        features: u64,
        accumulators: &mut [B::Allocation],
    ) -> Result<(), RuntimeError> {
        let mut views = Vec::with_capacity(contributions.len());
        for c in contributions {
            views.push(view(Site::Expert, self.op, *c)?);
        }
        let mut outputs = Vec::with_capacity(accumulators.len());
        for acc in accumulators.iter_mut() {
            outputs.push(view_mut(Site::Expert, self.op, acc)?);
        }
        self.memory
            .execute_rounded_weighted_accumulate_rows(
                &views,
                weights,
                counts,
                features,
                self.precision,
                &mut outputs,
            )
            .map_err(|e| Site::Expert.err(self.op, e))
    }
}

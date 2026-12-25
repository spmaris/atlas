//! Shared-expert tails and stream combines of several rows in one backend
//! call each; every row's result is what its own call would give.

use atlas_backend::{DeviceAllocationView, ModelBackend};
use atlas_core::{OperationKind, StoredDType, TensorRole};

use super::kernels::{Kernels, Site, step, view, view_mut};
use super::lifecycle::need;
use super::row::{Row, Shared};
use super::state::Scratch;
use crate::{Runtime, RuntimeError};

impl<B: ModelBackend> Runtime<B> {
    /// For more than one row: the shared expert of a sparse-experts operation
    /// once every row holds its routed sum and shared linears (leaving the
    /// result in `block`), or a stream combine once every row holds its
    /// inputs (leaving the result in `bundle`). Other cases stay per row.
    pub(super) fn qwen4_rows_tail(
        &mut self,
        index: usize,
        shared_args: &Shared<'_>,
        scratch: &mut Scratch<B::Allocation>,
        rows: &mut [Row<B::Allocation>],
    ) -> Result<(), RuntimeError> {
        let operation = &shared_args.operations[index];
        if rows.len() < 2 {
            return Ok(());
        }
        if matches!(operation.kind(), OperationKind::DraftInput) {
            return self.qwen4_rows_draft_input(index, shared_args, scratch, rows);
        }
        let mut k = Kernels::<B> {
            plan: &self.plan,
            store: &self.weights.device_store,
            memory: &mut self.device_memory,
            pool: &mut *scratch,
            op: index,
            precision: shared_args.precision,
            prompt_chunk: self.prompt_chunk,
        };
        match operation.kind() {
            OperationKind::SparseExperts { .. }
                if rows
                    .iter()
                    .all(|r| r.acc.is_some() && r.shared.len() == 3 && r.block.is_none()) =>
            {
                let group = need(operation.required_weight_groups().next())?;
                let outs = step!(k.shared_expert_rows(group, rows));
                for (row, out) in rows.iter_mut().zip(outs) {
                    if let Some(acc) = row.acc.take() {
                        k.put(acc);
                    }
                    let mut linears = std::mem::take(&mut row.shared);
                    k.recycle(&mut linears);
                    row.block = Some(out);
                }
            }
            OperationKind::StreamCombine { .. }
                if rows
                    .iter()
                    .all(|r| r.bundle.is_some() && r.block.is_some() && r.inject.is_some()) =>
            {
                let plan = need(operation.low_rank_hyper_connection())?;
                let group = need(rows[0].mix_group)?;
                let norm = step!(k.weight(group, TensorRole::HyperConnectionNormalization));
                let g = step!(k.hyper_geometry(plan, norm.dtype));
                let outs = step!(k.combine_rows(g, rows));
                for (row, out) in rows.iter_mut().zip(outs) {
                    for spent in [
                        row.bundle.take(),
                        row.block.take(),
                        row.inject.take(),
                        row.mixed.take(),
                    ]
                    .into_iter()
                    .flatten()
                    {
                        k.put(spent);
                    }
                    row.bundle = Some(out);
                }
            }
            _ => {}
        }
        Ok(())
    }
}

impl<B: ModelBackend> Kernels<'_, B> {
    /// `rows.len()` fresh buffers of `bytes`, all returned on failure.
    fn take_each(
        &mut self,
        site: Site,
        bytes: u64,
        rows: usize,
    ) -> Result<Vec<B::Allocation>, RuntimeError> {
        let mut outs = Vec::with_capacity(rows);
        for _ in 0..rows {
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

    /// `shared_expert` of every row, from its shared linears and routed sum.
    fn shared_expert_rows(
        &mut self,
        group: atlas_core::WeightGroupId,
        rows: &[Row<B::Allocation>],
    ) -> Result<Vec<B::Allocation>, RuntimeError> {
        let gate_proj = step!(self.weight(group, TensorRole::ExpertGateWeight));
        let [inter, hidden] = match gate_proj.shape {
            [inter, hidden] => [*inter, *hidden],
            _ => return Err(RuntimeError::ForwardContract),
        };
        let down = step!(self.weight(group, TensorRole::ExpertDownWeight));
        let element = match down.dtype {
            StoredDType::Bf16 => 2_u64,
            StoredDType::F32 => 4_u64,
            StoredDType::I8 => 1_u64,
            _ => return Err(RuntimeError::ForwardContract),
        };
        let mut outs = step!(self.take_each(Site::Expert, hidden * 4, rows.len()));
        let (op, precision) = (self.op, self.precision);
        let memory = &mut *self.memory;
        let result = (|| {
            let (mut gates, mut ups, mut bases, mut logits) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for row in rows {
                let [gate, up, logit] = row.shared.as_slice() else {
                    return Err(RuntimeError::ForwardContract);
                };
                gates.push(view(Site::Expert, op, gate)?);
                ups.push(view(Site::Expert, op, up)?);
                logits.push(view(Site::Expert, op, logit)?);
                bases.push(view(Site::Expert, op, need(row.acc.as_ref())?)?);
            }
            let weights = DeviceAllocationView::new(
                down.view.allocation(),
                down.view.offset(),
                hidden * inter * element,
            )
            .map_err(|e| Site::Expert.err(op, e))?;
            let scales = down
                .row_scales(0, hidden)
                .map_err(|e| Site::Expert.err(op, e))?;
            let mut views = Vec::with_capacity(outs.len());
            for out in &mut outs {
                views.push(view_mut(Site::Expert, op, out)?);
            }
            memory
                .execute_glu_linear_gated_add_rows(
                    &gates, &ups, weights, scales, inter, hidden, down.dtype, precision, &bases,
                    &logits, &mut views,
                )
                .map_err(|e| Site::Expert.err(op, e))
        })();
        if let Err(e) = result {
            self.recycle(&mut outs);
            return Err(e);
        }
        Ok(outs)
    }

    /// `combine` of every row's bundle, block output and inject coefficients.
    fn combine_rows(
        &mut self,
        g: atlas_backend::LowRankHyperGeometry,
        rows: &[Row<B::Allocation>],
    ) -> Result<Vec<B::Allocation>, RuntimeError> {
        let mut outs =
            step!(self.take_each(Site::Stream, g.streams() * g.hidden() * 4, rows.len()));
        let op = self.op;
        let memory = &mut *self.memory;
        let result = (|| {
            let (mut xs, mut blocks, mut injects) = (Vec::new(), Vec::new(), Vec::new());
            for row in rows {
                xs.push(view(Site::Stream, op, need(row.bundle.as_ref())?)?);
                blocks.push(view(Site::Stream, op, need(row.block.as_ref())?)?);
                injects.push(view(Site::Stream, op, need(row.inject.as_ref())?)?);
            }
            let mut views = Vec::with_capacity(outs.len());
            for out in &mut outs {
                views.push(view_mut(Site::Stream, op, out)?);
            }
            memory
                .execute_low_rank_hyper_combine_rows(&xs, &blocks, &injects, g, &mut views)
                .map_err(|e| Site::Stream.err(op, e))
        })();
        if let Err(e) = result {
            self.recycle(&mut outs);
            return Err(e);
        }
        Ok(outs)
    }
}

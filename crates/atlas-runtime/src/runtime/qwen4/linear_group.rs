use atlas_backend::{DeviceAllocationView, GroupRoute, ModelBackend, SequentialLinearSegment};
use atlas_core::StoredDType;

use super::kernels::{Kernels, Site, Weight, undo, undo_bk, view, view_mut};
use crate::RuntimeError;

/// Weights of a linear group with their output rows.
pub(super) type Members<'a, A, const N: usize> = [(Weight<'a, A>, u64); N];

/// `lin_group` members borrowed from owned `(weight, rows)` pairs.
pub(super) fn members<'w, 'a, A: atlas_backend::DeviceAllocation>(
    weights: &'w [(Weight<'a, A>, u64)],
) -> Vec<(&'w Weight<'a, A>, u64)> {
    weights.iter().map(|(w, rows)| (w, *rows)).collect()
}

/// Member indices grouped by stored dtype, in order of first appearance.
fn dtype_parts<A: atlas_backend::DeviceAllocation>(
    members: &[(&Weight<'_, A>, u64)],
) -> Vec<Vec<usize>> {
    let mut parts: Vec<(StoredDType, Vec<usize>)> = Vec::new();
    for (i, (w, _)) in members.iter().enumerate() {
        match parts.iter_mut().find(|(d, _)| *d == w.dtype) {
            Some((_, part)) => part.push(i),
            None => parts.push((w.dtype, vec![i])),
        }
    }
    parts.into_iter().map(|(_, part)| part).collect()
}

/// A routing run inside a `lin_group_with` launch: the logits are the output of member `router`,
/// the selection takes `top_k` ids and weights.
pub(super) struct GroupRouting<'r, A> {
    pub(super) router: usize,
    pub(super) top_k: usize,
    pub(super) selection: &'r mut A,
}

/// The routing as the dtype part that runs it sees it: logits, candidates, top-k, selection.
type PartRoute<'r, A> = (&'r A, usize, usize, &'r mut A);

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
        self.lin_group_with(input, members, cols, None)
            .map(|(outs, _)| outs)
    }

    /// `lin_group` that also runs `routing` in the launch of the first dtype part after the
    /// one holding the router member, when the backend can; the flag says whether it did.
    pub(super) fn lin_group_with(
        &mut self,
        input: &B::Allocation,
        members: &[(&Weight<'_, B::Allocation>, u64)],
        cols: u64,
        mut routing: Option<GroupRouting<'_, B::Allocation>>,
    ) -> Result<(Vec<B::Allocation>, bool), RuntimeError> {
        let dtype = match members.first() {
            Some((w, _)) => w.dtype,
            None => return Err(RuntimeError::ForwardContract),
        };
        if members.iter().all(|(w, _)| w.dtype == dtype) {
            return self.lin_group_part(input, members, cols, None);
        }
        // The backend call takes one dtype: one call per dtype, outputs back in member order.
        let mut slots: Vec<Option<B::Allocation>> = members.iter().map(|_| None).collect();
        let parts = dtype_parts(members);
        if let [_, _] = parts.as_slice()
            && let Some(done) = self.lin_group_mixed(input, members, cols, &parts, &mut routing)?
        {
            return Ok(done);
        }
        let attach = routing
            .as_ref()
            .and_then(|r| parts.iter().position(|part| part.contains(&r.router)))
            .map(|p| p + 1);
        let mut filled = false;
        for (n, part) in parts.into_iter().enumerate() {
            let subset: Vec<_> = part.iter().map(|&i| members[i]).collect();
            let route: Option<PartRoute<'_, B::Allocation>> = match routing.take() {
                Some(r) if Some(n) == attach => slots[r.router]
                    .as_ref()
                    .map(|logits| (logits, members[r.router].1 as usize, r.top_k, r.selection)),
                other => {
                    routing = other;
                    None
                }
            };
            match self.lin_group_part(input, &subset, cols, route) {
                Ok((outs, done)) => {
                    filled |= done;
                    for (i, a) in part.into_iter().zip(outs) {
                        slots[i] = Some(a);
                    }
                }
                Err(e) => {
                    let mut done: Vec<_> = slots.into_iter().flatten().collect();
                    self.recycle(&mut done);
                    return Err(e);
                }
            }
        }
        Ok((slots.into_iter().flatten().collect(), filled))
    }

    /// `lin_group` of members that share one stored dtype.
    fn lin_group_part(
        &mut self,
        input: &B::Allocation,
        members: &[(&Weight<'_, B::Allocation>, u64)],
        cols: u64,
        route: Option<PartRoute<'_, B::Allocation>>,
    ) -> Result<(Vec<B::Allocation>, bool), RuntimeError> {
        let dtype = match members.first() {
            Some((w, _)) => w.dtype,
            None => return Err(RuntimeError::ForwardContract),
        };
        let element = match dtype {
            StoredDType::Bf16 => 2_u64,
            StoredDType::F32 => 4_u64,
            StoredDType::I8 => 1_u64,
            _ => return Err(RuntimeError::ForwardContract),
        };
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
        match self.lin_group_call(input, members, cols, (dtype, element), &mut outs, route) {
            Ok(filled) => Ok((outs, filled)),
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
        (dtype, element): (StoredDType, u64),
        outs: &mut [B::Allocation],
        route: Option<PartRoute<'_, B::Allocation>>,
    ) -> Result<bool, RuntimeError> {
        let iv = match view(Site::Linear, self.op, input) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let mut segments = self.linear_segments(members, cols, element, outs)?;
        if let Some((logits, candidates, top_k, selection)) = route {
            let route = GroupRoute {
                logits: view(Site::Linear, self.op, logits)?,
                candidates,
                top_k,
                selection: view_mut(Site::Linear, self.op, selection)?,
            };
            match self.memory.execute_sequential_linear_group_routed(
                iv.reborrow(),
                &mut segments,
                cols,
                dtype,
                self.precision,
                route,
            ) {
                Ok(true) => return Ok(true),
                Ok(false) => {}
                Err(e) => return Err(Site::Linear.err(self.op, e)),
            }
        }
        match self.memory.execute_sequential_linear_group(
            iv,
            &mut segments,
            cols,
            dtype,
            self.precision,
        ) {
            Ok(()) => Ok(false),
            Err(e) => Err(Site::Linear.err(self.op, e)),
        }
    }

    /// `lin_group` of every input of `inputs` in one backend call: weights
    /// are read once for all of them and the outputs come back per input,
    /// bit-equal to one `lin_group` each.
    pub(super) fn lin_group_rows(
        &mut self,
        inputs: &[&B::Allocation],
        members: &[(&Weight<'_, B::Allocation>, u64)],
        cols: u64,
    ) -> Result<Vec<Vec<B::Allocation>>, RuntimeError> {
        let dtype = match members.first() {
            Some((w, _)) => w.dtype,
            None => return Err(RuntimeError::ForwardContract),
        };
        let element = match dtype {
            StoredDType::Bf16 => 2_u64,
            StoredDType::F32 => 4_u64,
            StoredDType::I8 => 1_u64,
            _ => return Err(RuntimeError::ForwardContract),
        };
        let mut outs: Vec<Vec<B::Allocation>> = Vec::with_capacity(inputs.len());
        if members.iter().any(|(w, _)| w.dtype != dtype) {
            let mut slots: Vec<Vec<Option<B::Allocation>>> = inputs
                .iter()
                .map(|_| members.iter().map(|_| None).collect())
                .collect();
            for part in dtype_parts(members) {
                let subset: Vec<_> = part.iter().map(|&i| members[i]).collect();
                match self.lin_group_rows(inputs, &subset, cols) {
                    Ok(rows) => {
                        for (slot, row) in slots.iter_mut().zip(rows) {
                            for (&i, a) in part.iter().zip(row) {
                                slot[i] = Some(a);
                            }
                        }
                    }
                    Err(e) => {
                        let done = slots.into_iter().map(|s| s.into_iter().flatten().collect());
                        return Err(self.recycle_rows(done.collect(), e));
                    }
                }
            }
            outs.extend(slots.into_iter().map(|s| s.into_iter().flatten().collect()));
            return Ok(outs);
        }
        for _ in inputs {
            let mut row = Vec::with_capacity(members.len());
            for (_, rows) in members {
                match self.take(Site::Linear, rows * 4) {
                    Ok(a) => row.push(a),
                    Err(e) => {
                        outs.push(row);
                        return Err(self.recycle_rows(outs, e));
                    }
                }
            }
            outs.push(row);
        }
        match self.lin_group_rows_call(inputs, members, cols, dtype, element, &mut outs) {
            Ok(()) => Ok(outs),
            Err(e) => Err(self.recycle_rows(outs, e)),
        }
    }

    fn recycle_rows(&mut self, outs: Vec<Vec<B::Allocation>>, error: RuntimeError) -> RuntimeError {
        for mut row in outs {
            self.recycle(&mut row);
        }
        error
    }

    fn lin_group_rows_call(
        &mut self,
        inputs: &[&B::Allocation],
        members: &[(&Weight<'_, B::Allocation>, u64)],
        cols: u64,
        dtype: StoredDType,
        element: u64,
        outs: &mut [Vec<B::Allocation>],
    ) -> Result<(), RuntimeError> {
        let mut views = Vec::with_capacity(inputs.len());
        for input in inputs {
            views.push(view(Site::Linear, self.op, *input)?);
        }
        let mut segments = Vec::with_capacity(inputs.len() * members.len());
        for row in outs.iter_mut() {
            for ((w, rows), out) in members.iter().zip(row.iter_mut()) {
                let weights = DeviceAllocationView::new(
                    w.view.allocation(),
                    w.view.offset(),
                    rows * cols * element,
                )
                .map_err(|e| Site::Linear.err(self.op, e))?;
                let row_scales = w
                    .row_scales(0, *rows)
                    .map_err(|e| Site::Linear.err(self.op, e))?;
                segments.push(SequentialLinearSegment {
                    weights,
                    row_scales,
                    output_features: *rows,
                    output: view_mut(Site::Linear, self.op, out)?,
                });
            }
        }
        self.memory
            .execute_sequential_linear_group_rows(
                &views,
                &mut segments,
                cols,
                dtype,
                self.precision,
            )
            .map_err(|e| Site::Linear.err(self.op, e))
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
            StoredDType::I8 => 1_u64,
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
        let sv = undo_bk!(self, held + out, Site::Expert, down.row_scales(0, hidden));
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
                sv,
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

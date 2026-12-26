use atlas_backend::{DeviceAllocationView, ModelBackend};
use atlas_core::{TensorRole, WeightGroupId};

use super::kernels::{Kernels, Site, keep, step, undo, undo_bk, view, view_mut};
use super::linear_group::members;
use super::row_buffers::part_mut;
use crate::RuntimeError;

/// A begun router readback: buffer, pending copy, logits per row.
pub(super) type RouterRead<B> = (
    <B as atlas_backend::DeviceMemoryBackend>::Allocation,
    <B as atlas_backend::AsyncF32ReadbackBackend>::Pending,
    usize,
);

fn round_bf16(value: f32) -> f32 {
    let bits = value.to_bits();
    let lsb = (bits >> 16) & 1;
    f32::from_bits(bits.wrapping_add(0x7FFF + lsb) >> 16 << 16)
}

/// Top-k experts of the router logits: f32 softmax (exp in f64, rounded to
/// f32, as the oracle), stable descending order (a tie goes to the lower expert
/// id), renormalisation by the left-to-right sum of the selected probabilities,
/// weights rounded to bf16. The expert ids are returned in selection order, not
/// sorted.
pub(super) fn select_experts(logits: &[f32], top_k: usize) -> (Vec<usize>, Vec<f32>) {
    let max = logits.iter().fold(f32::NEG_INFINITY, |m, l| m.max(*l));
    let exps: Vec<f32> = logits
        .iter()
        .map(|l| f64::from(l - max).exp() as f32)
        .collect();
    let total = exps.iter().fold(0.0_f32, |s, e| s + e);
    let probabilities: Vec<f32> = exps.iter().map(|e| e / total).collect();
    // Descending probability, ties to the lower id: the stable sort's order, found by selection.
    let rank = |a: &usize, b: &usize| {
        probabilities[*b]
            .total_cmp(&probabilities[*a])
            .then(a.cmp(b))
    };
    let mut order: Vec<usize> = (0..probabilities.len()).collect();
    if top_k < order.len() && top_k > 0 {
        order.select_nth_unstable_by(top_k - 1, rank);
    }
    order.truncate(top_k);
    order.sort_by(rank);
    let mut weights: Vec<f32> = order.iter().map(|i| probabilities[*i]).collect();
    let denominator = weights.iter().fold(0.0_f32, |s, w| s + w);
    for weight in &mut weights {
        *weight /= denominator;
        *weight = round_bf16(*weight);
    }
    (order, weights)
}

impl<B: ModelBackend> Kernels<'_, B> {
    /// Rounded router logits of one token, one per candidate expert. The readback
    /// is only begun while the device keeps working: with `shared`, the shared
    /// expert's input linears (independent of routing) are enqueued before the host
    /// waits for the logits, and their buffers are returned for `shared_expert`.
    pub(super) fn router_logits(
        &mut self,
        group: WeightGroupId,
        x: &B::Allocation,
        shared: Option<WeightGroupId>,
    ) -> Result<(Vec<f32>, Vec<B::Allocation>), RuntimeError> {
        let w = step!(self.weight(group, TensorRole::Weight));
        let (rows, cols) = match w.shape {
            [rows, cols] => (*rows, *cols),
            _ => return Err(RuntimeError::ForwardContract),
        };
        let out = step!(self.lin(x, &w, 0, rows, cols));
        let mut held = Vec::new();
        let mut logits = undo!(self, held + out, self.host_f32(rows as usize));
        let source = undo_bk!(
            self,
            held + out,
            Site::Router,
            DeviceAllocationView::new(&out, 0, rows * 4)
        );
        let pending = undo_bk!(
            self,
            held + out,
            Site::Router,
            self.memory.begin_read_f32(source, rows as usize)
        );
        if let Some(shared) = shared {
            held = undo!(self, held + out, self.shared_linears(shared, x));
        }
        undo_bk!(
            self,
            held + out,
            Site::Router,
            self.memory.finish_read_f32(pending, &mut logits)
        );
        self.put(out);
        Ok((logits, held))
    }

    /// `router_logits` of several rows into one buffer whose readback is
    /// begun: (buffer, pending read, logits per row). Work enqueued before
    /// `router_rows_finish` overlaps the copy.
    pub(super) fn router_rows_begin(
        &mut self,
        group: WeightGroupId,
        inputs: &[&B::Allocation],
    ) -> Result<RouterRead<B>, RuntimeError> {
        let (joined, rows) = step!(self.router_rows_joined(group, inputs));
        let total = (rows * inputs.len()) as u64;
        let op = self.op;
        let begun = DeviceAllocationView::new(&joined, 0, total * 4)
            .and_then(|source| self.memory.begin_read_f32(source, total as usize))
            .map_err(|e| Site::Router.err(op, e));
        match begun {
            Ok(pending) => Ok((joined, pending, rows)),
            Err(e) => {
                self.put(joined);
                Err(e)
            }
        }
    }

    /// The router logits of several rows in one device buffer, row after
    /// row: (buffer, logits per row).
    pub(super) fn router_rows_joined(
        &mut self,
        group: WeightGroupId,
        inputs: &[&B::Allocation],
    ) -> Result<(B::Allocation, usize), RuntimeError> {
        let w = step!(self.weight(group, TensorRole::Weight));
        let (rows, cols) = match w.shape {
            [rows, cols] => (*rows, *cols),
            _ => return Err(RuntimeError::ForwardContract),
        };
        let total = rows * inputs.len() as u64;
        let room = rows * self.row_room(inputs.len());
        let mut joined = step!(self.take(Site::Router, room * 4));
        let (op, precision) = (self.op, self.precision);
        let memory = &mut *self.memory;
        let run = (|| {
            let mut views = Vec::with_capacity(inputs.len());
            for input in inputs {
                views.push(view(Site::Router, op, *input)?);
            }
            let out = part_mut(Site::Router, op, &mut joined, total * 4)?;
            memory
                .execute_sequential_linear_rows_joined(
                    &views, w.view, w.scales, cols, rows, w.dtype, precision, out,
                )
                .map_err(|e| Site::Router.err(op, e))
        })();
        match run {
            Ok(()) => Ok((joined, rows as usize)),
            Err(e) => {
                self.put(joined);
                Err(e)
            }
        }
    }

    /// The logits of `router_rows_begin`, one vector per row.
    pub(super) fn router_rows_finish(
        &mut self,
        read: RouterRead<B>,
        inputs: usize,
    ) -> Result<Vec<Vec<f32>>, RuntimeError> {
        let (joined, pending, count) = read;
        let mut held = vec![joined];
        let mut host = undo!(self, held, self.host_f32(count * inputs));
        undo_bk!(
            self,
            held,
            Site::Router,
            self.memory.finish_read_f32(pending, &mut host)
        );
        self.recycle(&mut held);
        Ok(host.chunks(count.max(1)).map(<[f32]>::to_vec).collect())
    }

    pub(super) fn glu(
        &mut self,
        gate: &B::Allocation,
        up: &B::Allocation,
        features: u64,
    ) -> Result<B::Allocation, RuntimeError> {
        let mut out = step!(self.take(Site::Expert, features * 4));
        let mut held = Vec::new();
        let gv = undo!(self, held + out, view(Site::Expert, self.op, gate));
        let uv = undo!(self, held + out, view(Site::Expert, self.op, up));
        let ov = undo!(self, held + out, view_mut(Site::Expert, self.op, &mut out));
        undo_bk!(
            self,
            held + out,
            Site::Expert,
            self.memory
                .execute_rounded_glu(gv, uv, features, self.precision, ov)
        );
        Ok(out)
    }

    /// One routed expert: fused gate-up slice, GLU, down projection, added to
    /// `acc` scaled by its router weight. A packed group runs the same steps
    /// through the block-scaled E2M1 product.
    pub(super) fn expert(
        &mut self,
        group: WeightGroupId,
        x: &B::Allocation,
        router_weight: f32,
        acc: &mut B::Allocation,
    ) -> Result<(), RuntimeError> {
        // Held temporaries: gate, up, activation, contribution.
        let (mut held, hidden) = if self.is_packed_expert(group) {
            step!(self.packed_expert_product(group, x))
        } else {
            let gate_up = step!(self.weight(group, TensorRole::ExpertGateUpWeight));
            let (rows, hidden) = match gate_up.shape {
                [rows, hidden] if rows % 2 == 0 => (*rows, *hidden),
                _ => return Err(RuntimeError::ForwardContract),
            };
            let inter = rows / 2;
            let mut held = vec![step!(self.lin(x, &gate_up, 0, inter, hidden))];
            keep!(self, held, self.lin(x, &gate_up, inter, inter, hidden));
            keep!(self, held, self.glu(&held[0], &held[1], inter));
            let down = undo!(self, held, self.weight(group, TensorRole::ExpertDownWeight));
            keep!(self, held, self.lin(&held[2], &down, 0, hidden, inter));
            (held, hidden)
        };
        let cv = undo!(self, held, view(Site::Expert, self.op, &held[3]));
        let av = undo!(self, held, view_mut(Site::Expert, self.op, acc));
        undo_bk!(
            self,
            held,
            Site::Expert,
            self.memory.execute_rounded_weighted_accumulate(
                cv,
                router_weight,
                hidden,
                self.precision,
                av
            )
        );
        self.recycle(&mut held);
        Ok(())
    }

    /// The shared expert's gate, up and shared gate logit linears of `x`, which
    /// do not depend on the routed experts.
    pub(super) fn shared_linears(
        &mut self,
        group: WeightGroupId,
        x: &B::Allocation,
    ) -> Result<Vec<B::Allocation>, RuntimeError> {
        let (weights, hidden) = self.shared_weights(group)?;
        self.lin_group(x, &members(&weights), hidden)
    }

    /// The shared expert tail, gated and added to the routed sum `acc`; returns
    /// the block output. `held` is `shared_linears` output (gate, up, shared
    /// gate logit) and is returned to the pool on every path.
    pub(super) fn shared_expert(
        &mut self,
        group: WeightGroupId,
        mut held: Vec<B::Allocation>,
        acc: &B::Allocation,
    ) -> Result<B::Allocation, RuntimeError> {
        let gate_proj = undo!(self, held, self.weight(group, TensorRole::ExpertGateWeight));
        let (inter, hidden) = match gate_proj.shape {
            [inter, hidden] => (*inter, *hidden),
            _ => {
                self.recycle(&mut held);
                return Err(RuntimeError::ForwardContract);
            }
        };
        let down_proj = undo!(self, held, self.weight(group, TensorRole::ExpertDownWeight));
        let out = undo!(
            self,
            held,
            self.glu_linear_gated_add(&held[0], &held[1], &down_proj, acc, &held[2], inter, hidden)
        );
        self.recycle(&mut held);
        Ok(out)
    }
}

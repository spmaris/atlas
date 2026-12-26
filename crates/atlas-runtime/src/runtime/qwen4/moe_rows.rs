//! A whole sparse-MoE step of a few rows in one backend call, so that the
//! backend can run the parts that do not need each other at the same time.

use atlas_backend::{
    DeviceAllocationView, ModelBackend, PackedExpertTable, RoutedMoeRows, RoutedMoeRowsMut,
    StoredMatrix, large_routed_rows, large_routed_scratch_bytes, max_large_routed_rows,
};
use atlas_core::{Operation, StoredDType, TensorRole, WeightGroupId};

use super::kernels::{Kernels, Site, Weight, step, view, view_mut};
use super::lifecycle::need;
use super::linear_group::members;
use super::row::{Row, Shared};
use super::row_buffers::part_mut;
use super::state::Scratch;
use crate::{Runtime, RuntimeError, TokenExecution, WeightSource};

/// Buffers each row takes: shared gate, up and logit, activations, output.
const ROW_BUFFERS: usize = 5;

/// The groups a merged step reads besides the expert table.
struct MoeGroups {
    router: WeightGroupId,
    shared: WeightGroupId,
}

impl<B: ModelBackend> Runtime<B> {
    /// The step the routing operation deferred, leaving each row's result in
    /// `block`. When the backend has no merged form or the expert table went
    /// stale, the router and shared linears are launched as the routing
    /// operation would have and `false` is returned.
    pub(super) fn qwen4_rows_moe(
        &mut self,
        index: usize,
        shared_args: &Shared<'_>,
        scratch: &mut Scratch<B::Allocation>,
        rows: &mut [Row<B::Allocation>],
        measured: &mut TokenExecution,
    ) -> Result<bool, RuntimeError> {
        let operation = &shared_args.operations[index];
        let before = need(index.checked_sub(1).map(|i| &shared_args.operations[i]))?;
        let groups = MoeGroups {
            router: need(before.required_weight_groups().next())?,
            shared: need(operation.required_weight_groups().next())?,
        };
        let routed = need(operation.routed_weight_groups())?;
        let top_k = routed.max_active();
        let current = self.weights.device_store.generation();
        let entry = scratch.tables.remove(&index);
        self.weights
            .protect_weight_groups(routed.candidates().chain([groups.shared]));
        let mut k = Kernels::<B> {
            plan: &self.plan,
            store: &self.weights.device_store,
            memory: &mut self.device_memory,
            pool: &mut *scratch,
            op: index,
            precision: shared_args.precision,
            prompt_chunk: self.prompt_chunk,
        };
        let outs = {
            let mut xs = Vec::with_capacity(rows.len());
            for row in rows.iter() {
                xs.extend(row.mixed.as_ref());
            }
            match &entry {
                _ if xs.len() != rows.len() => Err(RuntimeError::ForwardContract),
                Some((Some(table), built))
                    if *built == current && table.candidates == routed.candidates().len() =>
                {
                    k.routed_moe_rows(table, &groups, top_k, &xs)
                }
                _ => Ok(None),
            }
        };
        if let Some(entry) = entry {
            k.pool.tables.insert(index, entry);
        }
        let Some(outs) = step!(outs) else {
            k.op = index - 1;
            let mut xs = Vec::with_capacity(rows.len());
            for row in rows.iter() {
                xs.push(need(row.mixed.as_ref())?);
            }
            let linears = step!(k.route_shared_rows(groups.router, Some(groups.shared), &xs));
            for (row, out) in rows.iter_mut().zip(linears) {
                row.shared = out;
            }
            return Ok(false);
        };
        for (row, out) in rows.iter_mut().zip(outs) {
            row.selection = None;
            row.block = Some(out);
            measured.summary.expert_execution_attempted = true;
            measured.summary.selected_expert_count += top_k as u64;
            measured.summary.executed_expert_count += top_k as u64;
            for _ in 0..top_k {
                measured.hit(WeightSource::DeviceResidentHit);
            }
        }
        Ok(true)
    }
}

/// A stored matrix as the merged call takes it.
fn matrix<A: atlas_backend::DeviceAllocation>(weight: Weight<'_, A>) -> StoredMatrix<'_, A> {
    StoredMatrix {
        weights: weight.view,
        row_scales: weight.scales,
        dtype: weight.dtype,
    }
}

impl<B: ModelBackend> Kernels<'_, B> {
    /// Launches the router of every row into `pool.routed` and, given the
    /// shared expert's group, returns each row's three shared linears.
    pub(super) fn route_shared_rows(
        &mut self,
        group: WeightGroupId,
        shared: Option<WeightGroupId>,
        inputs: &[&B::Allocation],
    ) -> Result<Vec<Vec<B::Allocation>>, RuntimeError> {
        let routed = step!(self.router_rows_joined(group, inputs));
        self.pool.routed = Some(routed);
        let Some(shared) = shared else {
            return Ok(Vec::new());
        };
        let (weights, hidden) = step!(self.shared_weights(shared));
        self.lin_group_rows(inputs, &members(&weights), hidden)
    }

    /// Every row's sparse-MoE result, or `None` with nothing launched.
    fn routed_moe_rows(
        &mut self,
        table: &PackedExpertTable<B::Allocation>,
        groups: &MoeGroups,
        top_k: usize,
        xs: &[&B::Allocation],
    ) -> Result<Option<Vec<B::Allocation>>, RuntimeError> {
        let (hidden, inter) = self.routed_geometry(table);
        let router = step!(self.weight(groups.router, TensorRole::Weight));
        let ([(gate, width), (up, _), (logit, _)], shared_hidden) =
            step!(self.shared_weights(groups.shared));
        let down = step!(self.weight(groups.shared, TensorRole::ExpertDownWeight));
        if hidden == 0 || shared_hidden != hidden {
            return Err(RuntimeError::ForwardContract);
        }
        let element = match down.dtype {
            StoredDType::Bf16 => 2_u64,
            StoredDType::F32 => 4_u64,
            StoredDType::I8 => 1_u64,
            _ => return Err(RuntimeError::ForwardContract),
        };
        let (rows, active) = (xs.len() as u64, top_k as u64);
        let room = self.row_room(xs.len());
        let (logit_row, picked_row) = (table.candidates as u64 * 4, active * 8);
        let mut sizes = vec![
            (Site::Router, room * logit_row),
            (Site::Expert, room * picked_row),
        ];
        for _ in xs {
            sizes.extend([
                (Site::Linear, width * 4),
                (Site::Linear, width * 4),
                (Site::Linear, 4),
                (Site::Expert, active * inter * 4),
                (Site::Expert, hidden * 4),
            ]);
        }
        // All taken before the call and returned after it: the parts overlap,
        // so no buffer of one may be reused by another.
        let mut taken = Vec::with_capacity(sizes.len());
        for (site, bytes) in sizes {
            match self.take(site, bytes) {
                Ok(a) => taken.push(a),
                Err(e) => {
                    self.recycle(&mut taken);
                    return Err(e);
                }
            }
        }
        let (op, precision) = (self.op, self.precision);
        let memory = &mut *self.memory;
        let result = (|| {
            let mut inputs = Vec::with_capacity(xs.len());
            for x in xs {
                inputs.push(view(Site::Expert, op, *x)?);
            }
            let down = StoredMatrix {
                weights: DeviceAllocationView::new(
                    down.view.allocation(),
                    down.view.offset(),
                    hidden * width * element,
                )
                .map_err(|e| Site::Expert.err(op, e))?,
                row_scales: down
                    .row_scales(0, hidden)
                    .map_err(|e| Site::Expert.err(op, e))?,
                dtype: down.dtype,
            };
            let [logits, selection, rest @ ..] = taken.as_mut_slice() else {
                return Err(RuntimeError::ForwardContract);
            };
            let mut targets = RoutedMoeRowsMut {
                logits: part_mut(Site::Router, op, logits, rows * logit_row)?,
                selection: part_mut(Site::Expert, op, selection, rows * picked_row)?,
                gates: Vec::with_capacity(xs.len()),
                ups: Vec::with_capacity(xs.len()),
                gate_logits: Vec::with_capacity(xs.len()),
                activations: Vec::with_capacity(xs.len()),
                outputs: Vec::with_capacity(xs.len()),
            };
            for row in rest.chunks_mut(ROW_BUFFERS) {
                let [gate, up, logit, activation, output] = row else {
                    return Err(RuntimeError::ForwardContract);
                };
                targets.gates.push(view_mut(Site::Linear, op, gate)?);
                targets.ups.push(view_mut(Site::Linear, op, up)?);
                targets.gate_logits.push(view_mut(Site::Linear, op, logit)?);
                targets
                    .activations
                    .push(view_mut(Site::Expert, op, activation)?);
                targets.outputs.push(view_mut(Site::Expert, op, output)?);
            }
            let operands = RoutedMoeRows {
                inputs,
                hidden,
                intermediate: inter,
                shared_width: width,
                table,
                top_k,
                precision,
                router: matrix(router),
                gate: matrix(gate),
                up: matrix(up),
                logit: matrix(logit),
                down,
            };
            memory
                .execute_routed_moe_rows(operands, targets)
                .map_err(|e| Site::Expert.err(op, e))
        })();
        let mut outs = Vec::with_capacity(xs.len());
        for (i, a) in taken.into_iter().enumerate() {
            let output = i >= 2 && (i - 2) % ROW_BUFFERS == ROW_BUFFERS - 1;
            if output && matches!(result, Ok(true)) {
                outs.push(a);
            } else {
                self.put(a);
            }
        }
        result.map(|launched| launched.then_some(outs))
    }

    /// The scratch of the grouped experts for a call of `rows` rows, or `None`
    /// when that call does not take it. A failed take returns `taken`.
    pub(super) fn large_experts_scratch(
        &mut self,
        rows: usize,
        top_k: usize,
        hidden: u64,
        taken: &mut Vec<B::Allocation>,
    ) -> Result<Option<B::Allocation>, RuntimeError> {
        let arithmetic = self.memory.linear_arithmetic();
        let most = max_large_routed_rows(arithmetic);
        if !(large_routed_rows(arithmetic)..=most).contains(&rows) || hidden == 0 {
            return Ok(None);
        }
        // One size for every call, so that the pool keeps one such buffer.
        let chunk = usize::try_from(self.prompt_chunk).map_or(most, |chunk| chunk.min(most));
        let Some(bytes) = large_routed_scratch_bytes(top_k, hidden, chunk.max(rows)) else {
            return Ok(None);
        };
        match self.take(Site::Expert, bytes) {
            Ok(a) => Ok(Some(a)),
            Err(e) => {
                self.recycle(taken);
                Err(e)
            }
        }
    }

    /// (hidden, intermediate) of the experts a device table holds; (0, 0) when unknown.
    pub(super) fn routed_geometry(
        &mut self,
        table: &PackedExpertTable<B::Allocation>,
    ) -> (u64, u64) {
        let geometry = table
            .candidates
            .checked_sub(1)
            .and_then(|_| self.plan.walk_operations().get(self.op))
            .and_then(Operation::routed_weight_groups)
            .and_then(|routed| routed.candidates().next())
            .map(|group| self.packed_expert(group));
        match geometry {
            Some(Ok([gate_up, _])) => expert_geometry(gate_up.codes.shape),
            _ => None,
        }
        .unwrap_or((0, 0))
    }
}

/// (hidden, intermediate) of packed experts from a gate-up codes shape.
pub(super) const fn expert_geometry(gate_up_codes: &[u64]) -> Option<(u64, u64)> {
    match gate_up_codes {
        [rows, half] if *rows % 2 == 0 => Some((*half * 2, *rows / 2)),
        _ => None,
    }
}

//! The routed experts of several rows in one fused backend call.

use atlas_backend::{
    MAX_PACKED_ROUTED_EXPERTS, ModelBackend, PackedExpertTable, PackedExpertViews,
};
use atlas_core::{
    ExecutionContext, ExecutionTraceId, Operation, OperationKind, RoutingPlan, TokenPosition,
    WeightGroupId,
};

use super::kernels::{Kernels, Site, step, view, view_mut};
use super::lifecycle::need;
use super::moe::select_experts;
use super::moe_rows::expert_geometry;
use super::row::{Row, Shared};
use super::row_buffers::{part, part_mut};
use super::state::Scratch;
use crate::{Runtime, RuntimeError, TokenExecution, WeightSource};

impl<B: ModelBackend> Runtime<B> {
    /// The routed sum of every row of a sparse-experts operation, left in each
    /// row's `acc` for `qwen4_row_op` to finish with the shared expert. Rows
    /// keep their own experts in ascending id order. Draft rows always run here;
    /// trunk rows only when several, packed and resident.
    pub(super) fn qwen4_rows_experts(
        &mut self,
        index: usize,
        shared_args: &Shared<'_>,
        scratch: &mut Scratch<B::Allocation>,
        rows: &mut [Row<B::Allocation>],
        measured: &mut TokenExecution,
    ) -> Result<(), RuntimeError> {
        let operation = &shared_args.operations[index];
        if matches!(operation.kind(), OperationKind::SparseExperts { .. })
            && std::mem::take(&mut scratch.deferred)
            && step!(self.qwen4_rows_moe(index, shared_args, scratch, rows, measured))
        {
            return Ok(());
        }
        if matches!(operation.kind(), OperationKind::SparseExperts { .. })
            && let Some(routed) = scratch.routed.take()
            && step!(self.qwen4_rows_routed(index, shared_args, scratch, rows, measured, routed))
        {
            return Ok(());
        }
        // The draft head's experts stay resident once `enable_qwen4_draft` ran.
        let draft = operation
            .required_weight_groups()
            .next()
            .is_some_and(|g| self.plan.is_draft_group(g));
        let Some(first) = rows.first().filter(|_| {
            (rows.len() > 1 || draft)
                && (self.weights.routed_resident() || draft)
                && matches!(operation.kind(), OperationKind::SparseExperts { .. })
        }) else {
            return Ok(());
        };
        let execution = ExecutionContext::new(
            ExecutionTraceId::new(0),
            first.token,
            TokenPosition::new(first.current),
        );
        let shared = need(operation.required_weight_groups().next())?;
        let routed = need(operation.routed_weight_groups())?;
        let candidates: Vec<WeightGroupId> = routed.candidates().collect();
        let mut chosen = Vec::with_capacity(rows.len());
        for row in rows.iter() {
            let (ids, weights) = need(row.selection.as_ref())?;
            let mut order: Vec<usize> = (0..ids.len()).collect();
            order.sort_by_key(|i| ids[*i]);
            let mut picked = Vec::with_capacity(order.len());
            for i in &order {
                picked.push((need(candidates.get(ids[*i]).copied())?, weights[*i]));
            }
            chosen.push(picked);
        }
        let packed = {
            let k = Kernels::<B> {
                plan: &self.plan,
                store: &self.weights.device_store,
                memory: &mut self.device_memory,
                pool: &mut *scratch,
                op: index,
                precision: shared_args.precision,
                prompt_chunk: self.prompt_chunk,
            };
            chosen
                .iter()
                .flatten()
                .all(|(group, _)| k.is_packed_expert(*group))
        };
        if !packed && draft {
            let groups = chosen.iter().flatten().map(|(g, _)| *g).chain([shared]);
            self.weights.protect_weight_groups(groups);
            return self.qwen4_rows_experts_unpacked(
                index,
                shared_args,
                scratch,
                rows,
                measured,
                &chosen,
                execution,
            );
        }
        if !packed || !self.weights.routed_resident() {
            return Ok(());
        }
        self.weights
            .protect_weight_groups(chosen.iter().flatten().map(|(g, _)| *g).chain([shared]));
        for (expert, _) in chosen.iter().flatten() {
            step!(self.qwen4_expert_resident(expert, index, execution, measured));
        }
        let mut xs = Vec::with_capacity(rows.len());
        for row in rows.iter() {
            xs.push(need(row.mixed.as_ref())?);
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
        let outs = step!(k.packed_experts_rows(&chosen, &xs));
        for ((row, out), picked) in rows.iter_mut().zip(outs).zip(&chosen) {
            row.selection = None;
            row.acc = Some(out);
            measured.summary.expert_execution_attempted = true;
            measured.summary.selected_expert_count += picked.len() as u64;
            measured.summary.executed_expert_count += picked.len() as u64;
        }
        Ok(())
    }

    /// `qwen4_rows_experts` from the router logits the routing operation left
    /// on the device: the backend selects every row's experts itself. When the
    /// cached table went stale since, the logits are read back and selected
    /// on the host instead and `false` is returned.
    fn qwen4_rows_routed(
        &mut self,
        index: usize,
        shared_args: &Shared<'_>,
        scratch: &mut Scratch<B::Allocation>,
        rows: &mut [Row<B::Allocation>],
        measured: &mut TokenExecution,
        (logits, count): (B::Allocation, usize),
    ) -> Result<bool, RuntimeError> {
        let operation = &shared_args.operations[index];
        let current = self.weights.device_store.generation();
        let (table, routed) = match (
            scratch.tables.remove(&index),
            operation.routed_weight_groups(),
        ) {
            (Some((Some(table), built)), Some(routed))
                if built == current
                    && table.candidates == count
                    && routed.candidates().len() == count
                    && rows.len() > 1 =>
            {
                (table, routed)
            }
            (entry, _) => {
                if let Some(entry) = entry {
                    scratch.tables.insert(index, entry);
                }
                return self.qwen4_rows_select(index, shared_args, scratch, rows, (logits, count));
            }
        };
        let top_k = routed.max_active();
        let groups = routed
            .candidates()
            .chain(operation.required_weight_groups().next());
        self.weights.protect_weight_groups(groups);
        let mut xs = Vec::with_capacity(rows.len());
        for row in rows.iter() {
            match row.mixed.as_ref() {
                Some(x) => xs.push(x),
                None => break,
            }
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
        let outs = match xs.len() == rows.len() {
            true => k.routed_experts_rows(&table, logits, top_k, &xs),
            false => {
                k.put(logits);
                Err(RuntimeError::ForwardContract)
            }
        };
        scratch.tables.insert(index, (Some(table), current));
        for (row, out) in rows.iter_mut().zip(step!(outs)) {
            row.selection = None;
            row.acc = Some(out);
            measured.summary.expert_execution_attempted = true;
            measured.summary.selected_expert_count += top_k as u64;
            measured.summary.executed_expert_count += top_k as u64;
            for _ in 0..top_k {
                measured.hit(WeightSource::DeviceResidentHit);
            }
        }
        Ok(true)
    }

    /// Host selection of every row from device router logits; returns `false`.
    fn qwen4_rows_select(
        &mut self,
        index: usize,
        shared_args: &Shared<'_>,
        scratch: &mut Scratch<B::Allocation>,
        rows: &mut [Row<B::Allocation>],
        (logits, count): (B::Allocation, usize),
    ) -> Result<bool, RuntimeError> {
        let mut k = Kernels::<B> {
            plan: &self.plan,
            store: &self.weights.device_store,
            memory: &mut self.device_memory,
            pool: &mut *scratch,
            op: index,
            precision: shared_args.precision,
            prompt_chunk: self.prompt_chunk,
        };
        let host = k.read_f32(&logits, count * rows.len());
        k.put(logits);
        let host = step!(host);
        let routing = index
            .checked_sub(1)
            .map(|i| shared_args.operations[i].routing());
        let Some(Some(RoutingPlan::Scored(plan))) = routing else {
            return Err(RuntimeError::ForwardContract);
        };
        let top_k = plan.top_k();
        for (row, logits) in rows.iter_mut().zip(host.chunks(count.max(1))) {
            row.selection = Some(select_experts(logits, top_k));
        }
        Ok(false)
    }
}

impl<B: ModelBackend> Kernels<'_, B> {
    /// `packed_experts` for every row: row `n` runs `chosen[n]` over `xs[n]`.
    fn packed_experts_rows(
        &mut self,
        chosen: &[Vec<(WeightGroupId, f32)>],
        xs: &[&B::Allocation],
    ) -> Result<Vec<B::Allocation>, RuntimeError> {
        let mut gate_ups = Vec::new();
        let mut downs = Vec::new();
        let mut weights = Vec::new();
        let mut counts = Vec::with_capacity(chosen.len());
        for picked in chosen {
            counts.push(picked.len());
            for (group, weight) in picked {
                let [gate_up, down] = step!(self.packed_expert(*group));
                gate_ups.push(gate_up);
                downs.push(down);
                weights.push(*weight);
            }
        }
        let (rows, hidden) = match gate_ups.first().map(|w| w.codes.shape) {
            Some([rows, half]) if rows % 2 == 0 => (*rows, *half * 2),
            _ => return Err(RuntimeError::ForwardContract),
        };
        if xs.len() != chosen.len() || !gate_ups.iter().chain(&downs).all(|w| w.stored_as_e2m1()) {
            return Err(RuntimeError::ForwardContract);
        }
        let inter = rows / 2;
        let mut experts = Vec::with_capacity(gate_ups.len());
        for (gate_up, down) in gate_ups.iter().zip(&downs) {
            experts.push(PackedExpertViews {
                gate_up: step!(gate_up.views(Site::Expert, self.op)),
                down: step!(down.views(Site::Expert, self.op)),
            });
        }
        // Each row's activation scratch followed by its output.
        let mut taken = Vec::with_capacity(2 * counts.len());
        for count in &counts {
            for bytes in [*count as u64 * inter * 4, hidden * 4] {
                match self.take(Site::Expert, bytes) {
                    Ok(a) => taken.push(a),
                    Err(e) => {
                        for a in taken {
                            self.put(a);
                        }
                        return Err(e);
                    }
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
            let mut activations = Vec::with_capacity(xs.len());
            let mut outputs = Vec::with_capacity(xs.len());
            for pair in taken.chunks_mut(2) {
                let [activation, output] = pair else {
                    return Err(RuntimeError::ForwardContract);
                };
                activations.push(view_mut(Site::Expert, op, activation)?);
                outputs.push(view_mut(Site::Expert, op, output)?);
            }
            memory
                .execute_packed_routed_experts_rows(
                    &inputs,
                    &experts,
                    &counts,
                    &weights,
                    hidden,
                    inter,
                    precision,
                    &mut activations,
                    &mut outputs,
                )
                .map_err(|e| Site::Expert.err(op, e))
        })();
        let mut outs = Vec::with_capacity(counts.len());
        for (i, a) in taken.into_iter().enumerate() {
            if result.is_ok() && i % 2 == 1 {
                outs.push(a);
            } else {
                self.put(a);
            }
        }
        result.map(|()| outs)
    }
}

impl<B: ModelBackend> Kernels<'_, B> {
    /// Whether every row's routed experts of sparse-experts operation `key`
    /// can be selected and run on the device with `top_k` experts each: all
    /// candidates packed and resident, and the backend built a table of them.
    /// The table is cached for the device store generation it was built at.
    pub(super) fn routes_on_device(
        &mut self,
        key: usize,
        experts: &Operation,
        top_k: usize,
    ) -> Result<bool, RuntimeError> {
        let generation = self.store.generation();
        match self.pool.tables.remove(&key) {
            Some(entry) if entry.1 == generation => {
                let usable = entry.0.is_some();
                self.pool.tables.insert(key, entry);
                return Ok(usable);
            }
            Some((Some(stale), _)) => self.put(stale.allocation),
            _ => {}
        }
        let Some(routed) = experts.routed_weight_groups() else {
            return Ok(false);
        };
        let candidates: Vec<WeightGroupId> = routed.candidates().collect();
        // Not cached: a missing candidate may become resident without a new generation.
        if !candidates.iter().all(|g| self.store.group(*g).is_some()) {
            return Ok(false);
        }
        let table = match top_k <= MAX_PACKED_ROUTED_EXPERTS && top_k == routed.max_active() {
            true => step!(self.expert_table(&candidates, top_k)),
            false => None,
        };
        let usable = table.is_some();
        self.pool.tables.insert(key, (table, generation));
        Ok(usable)
    }

    /// The backend's device table of the packed `candidates`, or `None`.
    fn expert_table(
        &mut self,
        candidates: &[WeightGroupId],
        top_k: usize,
    ) -> Result<Option<PackedExpertTable<B::Allocation>>, RuntimeError> {
        if candidates.is_empty() || !candidates.iter().all(|g| self.is_packed_expert(*g)) {
            return Ok(None);
        }
        let mut weights = Vec::with_capacity(candidates.len());
        for group in candidates {
            weights.push(step!(self.packed_expert(*group)));
        }
        if !weights.iter().flatten().all(|w| w.stored_as_e2m1()) {
            return Ok(None);
        }
        let Some((hidden, inter)) = weights
            .first()
            .and_then(|w| expert_geometry(w[0].codes.shape))
        else {
            return Ok(None);
        };
        let mut experts = Vec::with_capacity(weights.len());
        for [gate_up, down] in &weights {
            experts.push(PackedExpertViews {
                gate_up: step!(gate_up.views(Site::Expert, self.op)),
                down: step!(down.views(Site::Expert, self.op)),
            });
        }
        self.memory
            .packed_expert_table(&experts, hidden, inter, top_k)
            .map_err(|e| Site::Expert.err(self.op, e))
    }

    /// `packed_experts_rows` with each row's experts selected on the device
    /// from its `top_k` largest router logits; `logits` returns to the pool.
    fn routed_experts_rows(
        &mut self,
        table: &PackedExpertTable<B::Allocation>,
        logits: B::Allocation,
        top_k: usize,
        xs: &[&B::Allocation],
    ) -> Result<Vec<B::Allocation>, RuntimeError> {
        let (hidden, inter) = self.routed_geometry(table);
        // The selection scratch, then each row's activation scratch and output.
        let mut taken = vec![logits];
        let (rows, picked_row) = (xs.len() as u64, top_k as u64 * 8);
        let sizes = std::iter::once(self.row_room(xs.len()) * picked_row).chain(
            xs.iter()
                .flat_map(|_| [top_k as u64 * inter * 4, hidden * 4]),
        );
        for bytes in sizes {
            match self.take(Site::Expert, bytes.max(1)) {
                Ok(a) => taken.push(a),
                Err(e) => {
                    self.recycle(&mut taken);
                    return Err(e);
                }
            }
        }
        let mut large = step!(self.large_experts_scratch(xs.len(), top_k, hidden, &mut taken));
        let (op, precision) = (self.op, self.precision);
        let memory = &mut *self.memory;
        let result = (|| {
            if hidden == 0 {
                return Err(RuntimeError::ForwardContract);
            }
            let mut inputs = Vec::with_capacity(xs.len());
            for x in xs {
                inputs.push(view(Site::Expert, op, *x)?);
            }
            let [logits, selection, rest @ ..] = taken.as_mut_slice() else {
                return Err(RuntimeError::ForwardContract);
            };
            let mut activations = Vec::with_capacity(xs.len());
            let mut outputs = Vec::with_capacity(xs.len());
            for pair in rest.chunks_mut(2) {
                let [activation, output] = pair else {
                    return Err(RuntimeError::ForwardContract);
                };
                activations.push(view_mut(Site::Expert, op, activation)?);
                outputs.push(view_mut(Site::Expert, op, output)?);
            }
            memory
                .execute_routed_experts_rows(
                    part(Site::Expert, op, logits, rows * table.candidates as u64 * 4)?,
                    table,
                    top_k,
                    &inputs,
                    hidden,
                    inter,
                    precision,
                    part_mut(Site::Expert, op, selection, rows * picked_row)?,
                    &mut activations,
                    &mut outputs,
                    match large.as_mut() {
                        Some(a) => Some(view_mut(Site::Expert, op, a)?),
                        None => None,
                    },
                )
                .map_err(|e| Site::Expert.err(op, e))
        })();
        if let Some(a) = large {
            self.put(a);
        }
        let mut outs = Vec::with_capacity(xs.len());
        for (i, a) in taken.into_iter().enumerate() {
            // Outputs sit at 3, 5, 7, ... after the logits, selection and first activation.
            if result.is_ok() && i >= 3 && i % 2 == 1 {
                outs.push(a);
            } else {
                self.put(a);
            }
        }
        result.map(|()| outs)
    }
}

//! The routed experts of one row selected on the device from the router logits.

use atlas_backend::{ModelBackend, PackedExpertTable};
use atlas_core::{RoutingPlan, TensorRole, WeightGroupId};

use super::kernels::{Kernels, Site, step, undo, view, view_mut};
use super::linear_group::GroupRouting;
use super::moe::select_experts;
use super::row::Shared;
use super::state::Scratch;
use crate::{Runtime, RuntimeError, TokenExecution, WeightSource};

/// One row's router logits left on the device with the buffer the routed experts select into;
/// `filled` means the logits group launch already wrote the selection.
pub(super) struct DeviceRoute<A> {
    pub(super) logits: A,
    pub(super) count: usize,
    pub(super) selection: A,
    pub(super) filled: bool,
}

/// A row's device route and the shared expert's gate, up and shared gate logit linears.
pub(super) type RoutedLinears<A> = (DeviceRoute<A>, Vec<A>);

impl<B: ModelBackend> Kernels<'_, B> {
    /// The router logits of `x` left on the device, with the shared expert's linears when
    /// `shared` names it. The router joins the shared linears' launches so the routing can run
    /// in the one after the logits, when the backend does that.
    pub(super) fn route_device(
        &mut self,
        group: WeightGroupId,
        shared: Option<WeightGroupId>,
        x: &B::Allocation,
        top_k: usize,
        candidates: usize,
    ) -> Result<RoutedLinears<B::Allocation>, RuntimeError> {
        let w = step!(self.weight(group, TensorRole::Weight));
        let (rows, cols) = match w.shape {
            [rows, cols] => (*rows, *cols),
            _ => return Err(RuntimeError::ForwardContract),
        };
        if rows as usize != candidates {
            return Err(RuntimeError::ForwardContract);
        }
        let mut selection = step!(self.take(Site::Expert, (top_k as u64 * 8).max(1)));
        let mut held = Vec::new();
        let weights = match shared {
            Some(shared) => Some(undo!(self, held + selection, self.shared_weights(shared))),
            None => None,
        };
        let (logits, linears, filled) = match weights.filter(|(_, hidden)| *hidden == cols) {
            Some(([gate, up, logit], _)) => {
                let members = [
                    (&logit.0, logit.1),
                    (&w, rows),
                    (&gate.0, gate.1),
                    (&up.0, up.1),
                ];
                let routing = GroupRouting {
                    router: 1,
                    top_k,
                    selection: &mut selection,
                };
                let (outs, filled) = undo!(
                    self,
                    held + selection,
                    self.lin_group_with(x, &members, cols, Some(routing))
                );
                let Ok([logit, router, gate, up]) = <[B::Allocation; 4]>::try_from(outs) else {
                    held.push(selection);
                    return Err(RuntimeError::ForwardContract);
                };
                (router, vec![gate, up, logit], filled)
            }
            _ => {
                let logits = undo!(self, held + selection, self.lin(x, &w, 0, rows, cols));
                let linears = match shared {
                    Some(shared) => undo!(
                        self,
                        held + selection + logits,
                        self.shared_linears(shared, x)
                    ),
                    None => Vec::new(),
                };
                (logits, linears, false)
            }
        };
        let route = DeviceRoute {
            logits,
            count: rows as usize,
            selection,
            filled,
        };
        Ok((route, linears))
    }

    /// The routed sum of one row over `x` with the experts selected on the
    /// device from `logits`, or `None` when the backend does not run this
    /// table that way (nothing was launched). `logits` stays with the caller.
    fn routed_experts_one(
        &mut self,
        table: &PackedExpertTable<B::Allocation>,
        logits: &B::Allocation,
        (selection, selected): (&mut B::Allocation, bool),
        top_k: usize,
        x: &B::Allocation,
    ) -> Result<Option<B::Allocation>, RuntimeError> {
        let (hidden, inter) = self.routed_geometry(table);
        if hidden == 0 {
            return Err(RuntimeError::ForwardContract);
        }
        // The activation scratch, then the output.
        let mut taken = Vec::with_capacity(2);
        for bytes in [top_k as u64 * inter * 4, hidden * 4] {
            match self.take(Site::Expert, bytes.max(1)) {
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
            let [activation, output] = taken.as_mut_slice() else {
                return Err(RuntimeError::ForwardContract);
            };
            memory
                .execute_routed_experts_device(
                    view(Site::Expert, op, logits)?,
                    table,
                    top_k,
                    view(Site::Expert, op, x)?,
                    hidden,
                    inter,
                    precision,
                    selected,
                    view_mut(Site::Expert, op, selection)?,
                    view_mut(Site::Expert, op, activation)?,
                    view_mut(Site::Expert, op, output)?,
                )
                .map_err(|e| Site::Expert.err(op, e))
        })();
        let output = taken.pop();
        self.recycle(&mut taken);
        match (result, output) {
            (Ok(true), Some(output)) => Ok(Some(output)),
            (result, output) => {
                if let Some(output) = output {
                    self.put(output);
                }
                result.map(|_| None)
            }
        }
    }
}

impl<B: ModelBackend> Runtime<B> {
    /// The routed sum of one row from the router logits its routing
    /// operation left on the device. `None` when the cached table went stale
    /// or the backend does not run it: the logits are then read back and
    /// selected on the host into `selection`, and the caller takes the host
    /// path. `logits` returns to the pool either way.
    #[allow(
        clippy::too_many_arguments,
        reason = "the walk's operation context plus the row's operands"
    )]
    pub(super) fn qwen4_row_routed(
        &mut self,
        index: usize,
        shared_args: &Shared<'_>,
        scratch: &mut Scratch<B::Allocation>,
        x: &B::Allocation,
        route: DeviceRoute<B::Allocation>,
        selection: &mut Option<(Vec<usize>, Vec<f32>)>,
        measured: &mut TokenExecution,
    ) -> Result<Option<B::Allocation>, RuntimeError> {
        let operation = &shared_args.operations[index];
        let DeviceRoute {
            logits,
            count,
            selection: mut picked,
            filled,
        } = route;
        let routing = index
            .checked_sub(1)
            .map(|i| shared_args.operations[i].routing());
        let Some(Some(RoutingPlan::Scored(plan))) = routing else {
            scratch.put(logits);
            scratch.put(picked);
            return Err(RuntimeError::ForwardContract);
        };
        let top_k = plan.top_k();
        let current = self.weights.device_store.generation();
        let mut out = None;
        if let Some((table, built)) = scratch.tables.remove(&index) {
            let usable =
                table
                    .as_ref()
                    .zip(operation.routed_weight_groups())
                    .filter(|(table, routed)| {
                        built == current
                            && table.candidates == count
                            && routed.candidates().len() == count
                    });
            let ran = match usable {
                Some((table, routed)) => {
                    self.weights.protect_weight_groups(
                        routed
                            .candidates()
                            .chain(operation.required_weight_groups().next()),
                    );
                    let mut k = Kernels::<B> {
                        plan: &self.plan,
                        store: &self.weights.device_store,
                        memory: &mut self.device_memory,
                        pool: &mut *scratch,
                        op: index,
                        precision: shared_args.precision,
                        prompt_chunk: self.prompt_chunk,
                    };
                    k.routed_experts_one(table, &logits, (&mut picked, filled), top_k, x)
                }
                None => Ok(None),
            };
            scratch.tables.insert(index, (table, built));
            match ran {
                Ok(done) => out = done,
                Err(e) => {
                    scratch.put(logits);
                    scratch.put(picked);
                    return Err(e);
                }
            }
        }
        scratch.put(picked);
        if let Some(out) = out {
            scratch.put(logits);
            measured.summary.expert_execution_attempted = true;
            measured.summary.selected_expert_count += top_k as u64;
            measured.summary.executed_expert_count += top_k as u64;
            for _ in 0..top_k {
                measured.hit(WeightSource::DeviceResidentHit);
            }
            *selection = None;
            return Ok(Some(out));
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
        let host = k.read_f32(&logits, count);
        k.put(logits);
        *selection = Some(select_experts(&step!(host), top_k));
        Ok(None)
    }
}

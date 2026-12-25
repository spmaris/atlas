//! The draft head's BF16 routed experts of several rows in four backend calls.

use atlas_backend::ModelBackend;
use atlas_core::{ExecutionContext, TensorRole, WeightGroupId};

use super::kernels::{Kernels, Site, Weight, step};
use super::row::{Row, Shared};
use super::rows_calls::Pair;
use super::state::Scratch;
use crate::{Runtime, RuntimeError, TokenExecution};

/// Every row's experts in ascending id order with their router weights.
type Chosen = [Vec<(WeightGroupId, f32)>];

impl<B: ModelBackend> Kernels<'_, B> {
    /// Every row's routed sum over its unpacked experts: the gate and up
    /// slices of every (row, expert) in one call, their GLUs in one, the down
    /// projections in one, and every row's weighted accumulation in expert
    /// order in one. Each sum is what `expert` gives one expert at a time
    /// into a zeroed accumulator.
    pub(super) fn experts_rows(
        &mut self,
        chosen: &Chosen,
        xs: &[&B::Allocation],
        hidden: u64,
    ) -> Result<Vec<B::Allocation>, RuntimeError> {
        let mut gate_ups = Vec::new();
        let mut downs = Vec::new();
        let mut inter = None;
        for (group, _) in chosen.iter().flatten() {
            let gate_up = self.weight(*group, TensorRole::ExpertGateUpWeight)?;
            let rows = match gate_up.shape {
                [rows, cols] if rows % 2 == 0 && *cols == hidden => *rows / 2,
                _ => return Err(RuntimeError::ForwardContract),
            };
            if inter.is_some_and(|i| i != rows) {
                return Err(RuntimeError::ForwardContract);
            }
            inter = Some(rows);
            gate_ups.push(gate_up);
            downs.push(self.weight(*group, TensorRole::ExpertDownWeight)?);
        }
        let Some(inter) = inter else {
            return Err(RuntimeError::ForwardContract);
        };
        let mut accs = self.zeroed_rows(chosen.len(), hidden)?;
        match self.experts_rows_into(chosen, xs, &gate_ups, &downs, hidden, inter, &mut accs) {
            Ok(()) => Ok(accs),
            Err(e) => {
                self.recycle(&mut accs);
                Err(e)
            }
        }
    }

    fn zeroed_rows(
        &mut self,
        rows: usize,
        hidden: u64,
    ) -> Result<Vec<B::Allocation>, RuntimeError> {
        let mut accs = Vec::with_capacity(rows);
        for _ in 0..rows {
            match self.zeros(Site::Expert, hidden * 4) {
                Ok(a) => accs.push(a),
                Err(e) => {
                    self.recycle(&mut accs);
                    return Err(e);
                }
            }
        }
        Ok(accs)
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "the step is the selections, inputs, weights and geometry"
    )]
    fn experts_rows_into(
        &mut self,
        chosen: &Chosen,
        xs: &[&B::Allocation],
        gate_ups: &[Weight<'_, B::Allocation>],
        downs: &[Weight<'_, B::Allocation>],
        hidden: u64,
        inter: u64,
        accs: &mut [B::Allocation],
    ) -> Result<(), RuntimeError> {
        let mut pairs: Vec<Pair<'_, '_, B::Allocation>> = Vec::with_capacity(2 * gate_ups.len());
        let mut at = 0;
        for (picked, x) in chosen.iter().zip(xs) {
            for w in &gate_ups[at..at + picked.len()] {
                pairs.push((*x, w, 0));
                pairs.push((*x, w, inter));
            }
            at += picked.len();
        }
        let mut halves = self.lin_pairs(&pairs, inter, hidden)?;
        let gates: Vec<&B::Allocation> = halves.iter().step_by(2).collect();
        let ups: Vec<&B::Allocation> = halves.iter().skip(1).step_by(2).collect();
        let activated = self.glu_rows(&gates, &ups, inter);
        drop((gates, ups));
        self.recycle(&mut halves);
        let mut activated = activated?;
        let pairs: Vec<Pair<'_, '_, B::Allocation>> = activated
            .iter()
            .zip(downs)
            .map(|(a, w)| (a, w, 0))
            .collect();
        let contributions = self.lin_pairs(&pairs, hidden, inter);
        drop(pairs);
        self.recycle(&mut activated);
        let mut contributions = contributions?;
        let refs: Vec<&B::Allocation> = contributions.iter().collect();
        let weights: Vec<f32> = chosen.iter().flatten().map(|(_, w)| *w).collect();
        let counts: Vec<usize> = chosen.iter().map(Vec::len).collect();
        let result = self.accumulate_rows(&refs, &weights, &counts, hidden, accs);
        drop(refs);
        self.recycle(&mut contributions);
        result
    }
}

impl<B: ModelBackend> Runtime<B> {
    /// `qwen4_rows_experts` for the draft head's unpacked (BF16) experts,
    /// which `enable_qwen4_draft` keeps resident: every row's routed sum goes
    /// to its `acc` for `qwen4_rows_tail`'s shared expert.
    #[allow(
        clippy::too_many_arguments,
        reason = "the step is the walk's operation, rows and selections"
    )]
    pub(super) fn qwen4_rows_experts_unpacked(
        &mut self,
        index: usize,
        shared_args: &Shared<'_>,
        scratch: &mut Scratch<B::Allocation>,
        rows: &mut [Row<B::Allocation>],
        measured: &mut TokenExecution,
        chosen: &Chosen,
        execution: ExecutionContext,
    ) -> Result<(), RuntimeError> {
        for (expert, _) in chosen.iter().flatten() {
            step!(self.qwen4_expert_resident(expert, index, execution, measured));
        }
        let mut xs = Vec::with_capacity(rows.len());
        let mut hidden = None;
        for row in rows.iter() {
            let Some(x) = row.mixed.as_ref() else {
                return Err(RuntimeError::ForwardContract);
            };
            if hidden.is_some_and(|h| h != row.hidden) {
                return Err(RuntimeError::ForwardContract);
            }
            hidden = Some(row.hidden);
            xs.push(x);
        }
        let Some(hidden) = hidden else {
            return Ok(());
        };
        let mut k = Kernels::<B> {
            plan: &self.plan,
            store: &self.weights.device_store,
            memory: &mut self.device_memory,
            pool: &mut *scratch,
            op: index,
            precision: shared_args.precision,
            prompt_chunk: self.prompt_chunk,
        };
        let outs = step!(k.experts_rows(chosen, &xs, hidden));
        for ((row, out), picked) in rows.iter_mut().zip(outs).zip(chosen) {
            row.selection = None;
            row.acc = Some(out);
            measured.summary.expert_execution_attempted = true;
            measured.summary.selected_expert_count += picked.len() as u64;
            measured.summary.executed_expert_count += picked.len() as u64;
        }
        Ok(())
    }
}

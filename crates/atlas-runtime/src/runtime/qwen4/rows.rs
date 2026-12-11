use atlas_backend::{LowRankHyperWeights, ModelBackend};
use atlas_core::{
    AttentionPlan, ExecutionContext, ExecutionTraceId, LowRankHyperConnectionPlan, OperationKind,
    RoutingPlan, ScoredRoutingPlan, TensorRole, TokenPosition, WeightGroupId,
};

use super::kernels::{Kernels, Site, bk, step, view, view_mut};
use super::lifecycle::need;
use super::linear_group::members;
use super::moe::select_experts;
use super::row::{Row, Shared};
use super::state::{LayerState, Scratch};
use crate::{Runtime, RuntimeError, TokenExecution};

impl<B: ModelBackend> Runtime<B> {
    /// The input projections of operation `index` for every row at once, read
    /// back by `qwen4_row_op`: the mixers' into `pre`, the shared expert's
    /// (enqueued with the routing operation) into `shared`.
    pub(super) fn qwen4_rows_op(
        &mut self,
        index: usize,
        shared_args: &Shared<'_>,
        layers: &mut [LayerState<B::Allocation>],
        scratch: &mut Scratch<B::Allocation>,
        rows: &mut [Row<B::Allocation>],
        measured: &mut TokenExecution,
    ) -> Result<(), RuntimeError> {
        let operations = shared_args.operations;
        let operation = &operations[index];
        let next = operations.get(index + 1);
        let shared = match (operation.kind(), next) {
            (OperationKind::Routing { .. }, Some(next))
                if matches!(next.kind(), OperationKind::SparseExperts { .. }) =>
            {
                next.required_weight_groups().next()
            }
            _ => None,
        };
        let mixer = matches!(
            operation.kind(),
            OperationKind::TokenMix { .. } | OperationKind::Attention { .. }
        );
        let routing = match operation.routing() {
            Some(RoutingPlan::Scored(plan)) => Some(plan),
            _ => None,
        };
        let stream_mix = operation
            .low_rank_hyper_connection()
            .filter(|_| matches!(operation.kind(), OperationKind::StreamMix { .. }));
        let Some(first) = rows
            .first()
            .filter(|_| rows.len() > 1 && (mixer || routing.is_some() || stream_mix.is_some()))
        else {
            return Ok(());
        };
        let execution = ExecutionContext::new(
            ExecutionTraceId::new(0),
            first.token,
            TokenPosition::new(first.current),
        );
        for required in operation.required_weight_groups() {
            step!(self.qwen4_ensure(required, index, execution, measured));
        }
        if let Some(shared) = shared {
            step!(self.qwen4_ensure(shared, index + 1, execution, measured));
        }
        let mut k = Kernels::<B> {
            plan: &self.plan,
            store: &self.weights.device_store,
            memory: &mut self.device_memory,
            pool: scratch,
            op: index,
            precision: shared_args.precision,
        };
        let group = need(operation.required_weight_groups().next())?;
        if let Some(plan) = stream_mix {
            let mut bundles = Vec::with_capacity(rows.len());
            for row in rows.iter() {
                bundles.push(need(row.bundle.as_ref())?);
            }
            let outs = k.mix_rows(group, plan, &bundles)?;
            for (row, (mixed, inject)) in rows.iter_mut().zip(outs) {
                row.mixed = Some(mixed);
                row.inject = inject;
                row.mix_group = Some(group);
            }
            return Ok(());
        }
        let mut inputs = Vec::with_capacity(rows.len());
        for row in rows.iter() {
            inputs.push(need(row.mixed.as_ref())?);
        }
        if let Some(plan) = routing {
            let all = k.router_logits_rows(group, &inputs)?;
            let Some(shared) = shared else {
                return select_rows(rows, all, plan);
            };
            let (weights, hidden) = k.shared_weights(shared)?;
            let outs = k.lin_group_rows(&inputs, &members(&weights), hidden)?;
            for (row, out) in rows.iter_mut().zip(outs) {
                row.shared = out;
            }
            return select_rows(rows, all, plan);
        }
        let (weights, cols) = match (operation.token_mix(), operation.attention(), shared) {
            (_, _, Some(shared)) => {
                let (weights, hidden) = k.shared_weights(shared)?;
                (weights.into_iter().collect::<Vec<_>>(), hidden)
            }
            (Some(plan), _, None) => (
                k.token_mix_weights(group, plan)?.into_iter().collect(),
                plan.hidden_size(),
            ),
            (None, Some(AttentionPlan::Grouped(plan)), None) => (
                k.attention_weights(group, plan)?.into_iter().collect(),
                plan.hidden_size(),
            ),
            _ => return Err(RuntimeError::ForwardContract),
        };
        // The delta-net recurrence of every row in one call, in row order.
        let recurrence = match (operation.token_mix(), shared) {
            (Some(plan), None) => match layers.get_mut(index) {
                Some(LayerState::TokenMix { conv, recurrent }) => Some((plan, conv, recurrent)),
                _ => return Err(RuntimeError::ForwardContract),
            },
            _ => None,
        };
        let outs = k.lin_group_rows(&inputs, &members(&weights), cols)?;
        if let Some((plan, conv, recurrent)) = recurrence {
            let gated = k.token_mix_rows(group, plan, outs, conv, recurrent)?;
            for (row, gated) in rows.iter_mut().zip(gated) {
                if let Some(spent) = row.block.replace(gated) {
                    k.put(spent);
                }
            }
            return Ok(());
        }
        for (row, out) in rows.iter_mut().zip(outs) {
            match shared {
                Some(_) => row.shared = out,
                None => row.pre = out,
            }
        }
        Ok(())
    }

    /// The mixers' output projections of operation `index` for every row at
    /// once, deferred by `qwen4_row_op` when `chunked`.
    pub(super) fn qwen4_rows_post(
        &mut self,
        index: usize,
        shared_args: &Shared<'_>,
        scratch: &mut Scratch<B::Allocation>,
        rows: &mut [Row<B::Allocation>],
    ) -> Result<(), RuntimeError> {
        let operation = &shared_args.operations[index];
        if !shared_args.chunked {
            return Ok(());
        }
        let (role, hidden, cols) = match (operation.token_mix(), operation.attention()) {
            (Some(plan), _) => (
                TensorRole::LinearAttentionOutputWeight,
                plan.hidden_size(),
                plan.value_width(),
            ),
            (None, Some(AttentionPlan::Grouped(plan))) => (
                TensorRole::AttentionOutputWeight,
                plan.hidden_size(),
                u64::from(plan.heads()) * u64::from(plan.head_dim()),
            ),
            _ => return Ok(()),
        };
        let mut k = Kernels::<B> {
            plan: &self.plan,
            store: &self.weights.device_store,
            memory: &mut self.device_memory,
            pool: scratch,
            op: index,
            precision: shared_args.precision,
        };
        let w = k.weight(need(operation.required_weight_groups().next())?, role)?;
        let mut inputs = Vec::with_capacity(rows.len());
        for row in rows.iter() {
            inputs.push(need(row.block.as_ref())?);
        }
        let outs = k.lin_group_rows(&inputs, &[(&w, hidden)], cols)?;
        for (row, out) in rows.iter_mut().zip(outs) {
            for projected in out {
                if let Some(spent) = row.block.replace(projected) {
                    k.put(spent);
                }
            }
        }
        Ok(())
    }
}

/// Each row's expert selection from its router logits.
fn select_rows<A>(
    rows: &mut [Row<A>],
    all: Vec<Vec<f32>>,
    plan: &ScoredRoutingPlan,
) -> Result<(), RuntimeError> {
    for (row, logits) in rows.iter_mut().zip(all) {
        if logits.len() != plan.candidates().len() {
            return Err(RuntimeError::ForwardContract);
        }
        row.selection = Some(select_experts(&logits, plan.top_k()));
    }
    Ok(())
}

/// A row's mixed hidden vector and, at an injecting site, its coefficients.
type Mixed<A> = (A, Option<A>);

impl<B: ModelBackend> Kernels<'_, B> {
    /// `mix` of every bundle in one backend call: (mixed, inject) per bundle.
    fn mix_rows(
        &mut self,
        group: WeightGroupId,
        p: LowRankHyperConnectionPlan,
        bundles: &[&B::Allocation],
    ) -> Result<Vec<Mixed<B::Allocation>>, RuntimeError> {
        let norm = self.weight(group, TensorRole::HyperConnectionNormalization)?;
        let down = self.weight(group, TensorRole::HyperConnectionDownWeight)?;
        let up = self.weight(group, TensorRole::HyperConnectionUpWeight)?;
        let inject_weight = match p.has_inject() {
            true => Some(self.weight(group, TensorRole::HyperConnectionInjectWeight)?),
            false => None,
        };
        let g = self.hyper_geometry(p, norm.dtype)?;
        let mut mixed = Vec::with_capacity(bundles.len());
        let mut injects = Vec::with_capacity(bundles.len());
        let taken = self.take_rows(
            bundles.len(),
            p,
            inject_weight.is_some(),
            &mut mixed,
            &mut injects,
        );
        let run = taken.and_then(|()| {
            let mut sources = Vec::with_capacity(bundles.len());
            for bundle in bundles {
                sources.push(view(Site::Stream, self.op, *bundle)?);
            }
            let mut outs = Vec::with_capacity(mixed.len());
            for m in &mut mixed {
                outs.push(view_mut(Site::Stream, self.op, m)?);
            }
            let mut coefficients = Vec::with_capacity(injects.len());
            for c in &mut injects {
                coefficients.push(view_mut(Site::Stream, self.op, c)?);
            }
            let weights = LowRankHyperWeights {
                norm: norm.view,
                down: down.view,
                up: up.view,
            };
            bk!(
                self,
                Site::Stream,
                self.memory.execute_low_rank_hyper_mix_rows(
                    &sources,
                    &weights,
                    inject_weight.map(|w| w.view),
                    &mut coefficients,
                    g,
                    &mut outs,
                )
            );
            Ok(())
        });
        if let Err(error) = run {
            self.recycle(&mut mixed);
            self.recycle(&mut injects);
            return Err(error);
        }
        let mut injects = injects.into_iter();
        Ok(mixed.into_iter().map(|m| (m, injects.next())).collect())
    }

    fn take_rows(
        &mut self,
        count: usize,
        p: LowRankHyperConnectionPlan,
        inject: bool,
        mixed: &mut Vec<B::Allocation>,
        injects: &mut Vec<B::Allocation>,
    ) -> Result<(), RuntimeError> {
        for _ in 0..count {
            mixed.push(self.take(Site::Stream, p.hidden() * 4)?);
            if inject {
                injects.push(self.take(Site::Stream, u64::from(p.streams()) * 4)?);
            }
        }
        Ok(())
    }
}

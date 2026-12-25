use atlas_backend::{LowRankHyperWeights, MAX_ROUTED_MOE_ROWS, ModelBackend};
use atlas_core::{
    AttentionPlan, ExecutionContext, ExecutionTraceId, LowRankHyperConnectionPlan, OperationKind,
    RoutingPlan, ScoredRoutingPlan, TensorRole, TokenMixPlan, TokenPosition, WeightGroupId,
};

use super::attention_rows::{attends_together, attention_streams};
use super::attention_sequence::{SequenceProjection, attention_sequences, sequence_projection};
use super::gather::{Pick, Picked};
use super::kernels::{Kernels, Site, bk, step, view, view_mut};
use super::lifecycle::need;
use super::linear_group::members;
use super::moe::select_experts;
use super::row::{Lane, Row, Shared};
use super::state::{LayerState, Scratch};
use super::streams::{StreamOutput, StreamWants};
use crate::{Runtime, RuntimeError, TokenExecution};

impl<B: ModelBackend> Runtime<B> {
    /// The language-model head of operation `index` for every row at once.
    pub(super) fn qwen4_rows_head(
        &mut self,
        index: usize,
        shared_args: &Shared<'_>,
        scratch: &mut Scratch<B::Allocation>,
        rows: &mut [Row<B::Allocation>],
        measured: &mut TokenExecution,
        pick: Pick,
    ) -> Result<Picked, RuntimeError> {
        let operation = &shared_args.operations[index];
        let first = need(rows.first())?;
        let execution = ExecutionContext::new(
            ExecutionTraceId::new(0),
            first.token,
            TokenPosition::new(first.current),
        );
        let hidden = first.hidden();
        let group = need(operation.required_weight_groups().next())?;
        step!(self.qwen4_ensure(group, index, execution, measured));
        let mut k = Kernels::<B> {
            plan: &self.plan,
            store: &self.weights.device_store,
            memory: &mut self.device_memory,
            pool: scratch,
            op: index,
            precision: shared_args.precision,
            prompt_chunk: self.prompt_chunk,
        };
        let mut inputs = Vec::with_capacity(rows.len());
        for row in rows.iter().filter(|row| row.wants != StreamWants::Nothing) {
            inputs.push(need(row.mixed.as_ref())?);
        }
        // A lone wanted row takes the single-row head, as a lone decode does.
        let head = match inputs.as_slice() {
            [] => Picked::Logits(Vec::new()),
            [only] if pick != Pick::Greedy => Picked::Logits(vec![k.lm_head(group, only, hidden)?]),
            _ if pick == Pick::Each => {
                let wants = rows.iter().map(|row| row.wants);
                let wants: Vec<_> = wants.filter(|w| *w != StreamWants::Nothing).collect();
                Picked::Each(k.lm_head_each(group, &inputs, hidden, &wants)?)
            }
            _ => match &self.draft_vocabulary {
                Some(subset) if pick == Pick::Greedy && index >= self.plan.trunk_len() => {
                    k.draft_vocabulary_rows(subset, &inputs, hidden)?
                }
                _ => k.lm_head_rows(group, &inputs, hidden, pick)?,
            },
        };
        for row in rows.iter_mut() {
            if let Some(last) = row.mixed.take() {
                k.put(last);
            }
        }
        let mut wanted = match head {
            Picked::Logits(logits) => logits.into_iter(),
            Picked::Picks(picks) => return Ok(Picked::Picks(picks)),
            Picked::Tops(tops) => return Ok(Picked::Tops(tops)),
            Picked::Each(outputs) => {
                let mut wanted = outputs.into_iter();
                let every = rows.iter().map(|row| match row.wants {
                    StreamWants::Nothing => Ok(StreamOutput::Nothing),
                    _ => wanted.next().ok_or(RuntimeError::ForwardContract),
                });
                return every.collect::<Result<_, _>>().map(Picked::Each);
            }
        };
        let logits: Vec<Vec<f32>> = rows
            .iter()
            .map(|row| {
                if row.wants != StreamWants::Nothing {
                    wanted.next().unwrap_or_default()
                } else {
                    Vec::new()
                }
            })
            .collect();
        Ok(Picked::Logits(logits))
    }

    /// The input projections of operation `index` for every row at once, read
    /// back by `qwen4_row_op`: the mixers' into `pre`, the shared expert's
    /// (enqueued with the routing operation) into `shared`.
    pub(super) fn qwen4_rows_op(
        &mut self,
        index: usize,
        shared_args: &Shared<'_>,
        lanes: &mut [Lane<'_, B::Allocation>],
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
            prompt_chunk: self.prompt_chunk,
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
            let device = match next.filter(|_| self.weights.routed_resident()) {
                Some(experts) if matches!(experts.kind(), OperationKind::SparseExperts { .. }) => {
                    k.routes_on_device(index + 1, experts, plan.top_k())?
                }
                _ => false,
            };
            if device {
                if shared.is_some() && inputs.len() <= MAX_ROUTED_MOE_ROWS {
                    k.pool.deferred = true;
                } else {
                    let linears = k.route_shared_rows(group, shared, &inputs)?;
                    for (row, out) in rows.iter_mut().zip(linears) {
                        row.shared = out;
                    }
                }
                // The routing operation of each row is done; `qwen4_rows_experts` selects.
                for row in rows.iter_mut() {
                    row.selection = Some((Vec::new(), Vec::new()));
                }
                return Ok(());
            }
            let read = k.router_rows_begin(group, &inputs)?;
            let count = inputs.len();
            if let Some(shared) = shared {
                let (weights, hidden) = k.shared_weights(shared)?;
                let outs = k.lin_group_rows(&inputs, &members(&weights), hidden)?;
                for (row, out) in rows.iter_mut().zip(outs) {
                    row.shared = out;
                }
            }
            let all = k.router_rows_finish(read, count)?;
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
            (None, Some(AttentionPlan::Grouped(plan)), None) => {
                let mut weights: Vec<_> = k.attention_weights(group, plan)?.into_iter().collect();
                let projection = match attends_together(plan, rows) {
                    true => Some(SequenceProjection::Key),
                    false => sequence_projection(plan, rows),
                };
                match projection.filter(|_| plan.indexer().is_some()) {
                    Some(SequenceProjection::Key) => {
                        weights.push(k.indexer_key_weight(group, plan)?);
                    }
                    Some(SequenceProjection::Whole) => {
                        weights.push(k.indexer_weight(group, plan)?);
                    }
                    None => {}
                }
                (weights, plan.hidden_size())
            }
            _ => return Err(RuntimeError::ForwardContract),
        };
        let recurrence = match (operation.token_mix(), shared) {
            (Some(plan), None) => Some(plan),
            _ => None,
        };
        let outs = k.lin_group_rows(&inputs, &members(&weights), cols)?;
        if let Some(plan) = recurrence {
            if rows.windows(2).all(|pair| pair[0].stream < pair[1].stream) && rows.len() > 1 {
                return token_mix_streams(&mut k, (group, plan, index), rows, lanes, outs);
            }
            // The delta-net recurrence of each run of one stream's rows in one call, in row order.
            let mut outs = outs.into_iter();
            let mut start = 0;
            while let Some(stream) = rows.get(start).map(|row| row.stream) {
                let run = rows[start..]
                    .iter()
                    .take_while(|row| row.stream == stream)
                    .count();
                let pres: Vec<_> = outs.by_ref().take(run).collect();
                let Some(lane) = lanes.get_mut(stream) else {
                    for mut pre in pres {
                        k.recycle(&mut pre);
                    }
                    return Err(RuntimeError::ForwardContract);
                };
                let slots = lane.split.as_deref_mut().and_then(|s| s.get_mut(index));
                let Some(LayerState::TokenMix { conv, recurrent }) = lane.layers.get_mut(index)
                else {
                    for mut pre in pres {
                        k.recycle(&mut pre);
                    }
                    return Err(RuntimeError::ForwardContract);
                };
                let slots = slots.map_or(&mut [][..], Vec::as_mut_slice);
                let gated = k.token_mix_rows(group, plan, pres, (conv, recurrent), slots)?;
                for (row, gated) in rows[start..start + run].iter_mut().zip(gated) {
                    if let Some(spent) = row.block.replace(gated) {
                        k.put(spent);
                    }
                }
                start += run;
            }
            return Ok(());
        }
        let outs = match (operation.attention(), shared) {
            (Some(AttentionPlan::Grouped(plan)), None) => {
                let at = (group, plan, index);
                let outs = match attention_streams(&mut k, at, rows, lanes, outs)? {
                    Some(outs) => outs,
                    None => return Ok(()),
                };
                match attention_sequences(&mut k, at, rows, lanes, outs)? {
                    Some(outs) => outs,
                    None => return Ok(()),
                }
            }
            _ => outs,
        };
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
            prompt_chunk: self.prompt_chunk,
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
                down_scale: down.scales,
                up: up.view,
                up_scale: up.scales,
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

/// One row of each of several streams, in rising stream order, through the
/// recurrence in one call; each row's gated output goes to its `block`.
fn token_mix_streams<B: ModelBackend>(
    k: &mut Kernels<'_, B>,
    (group, plan, index): (WeightGroupId, TokenMixPlan, usize),
    rows: &mut [Row<B::Allocation>],
    lanes: &mut [Lane<'_, B::Allocation>],
    mut outs: Vec<Vec<B::Allocation>>,
) -> Result<(), RuntimeError> {
    let mut states = Vec::with_capacity(rows.len());
    let mut wanted = rows.iter().map(|row| row.stream).peekable();
    for (stream, lane) in lanes.iter_mut().enumerate() {
        if wanted.peek() != Some(&stream) {
            continue;
        }
        wanted.next();
        match lane.layers.get_mut(index) {
            Some(LayerState::TokenMix { conv, recurrent }) => states.push((conv, recurrent)),
            _ => break,
        }
    }
    if states.len() != rows.len() {
        for pre in &mut outs {
            k.recycle(pre);
        }
        return Err(RuntimeError::ForwardContract);
    }
    let gated = k.token_mix_streams(group, plan, outs, &mut states)?;
    for (row, gated) in rows.iter_mut().zip(gated) {
        if let Some(spent) = row.block.replace(gated) {
            k.put(spent);
        }
    }
    Ok(())
}

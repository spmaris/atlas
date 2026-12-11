use atlas_backend::{DeviceAllocation, ModelBackend};
use atlas_core::{
    ActivationPrecision, AttentionPlan, ExecutionContext, ExecutionTraceId, Operation,
    OperationKind, RoutingPlan, TensorRole, TokenId, TokenPosition, WeightGroupId,
};

use super::kernels::{Kernels, Site, step};
use super::lifecycle::need;
use super::moe::select_experts;
use super::ngram::PendingNgramRows;
use super::state::{LayerState, Scratch};
use crate::{Runtime, RuntimeError, TokenExecution};

/// One prompt row in flight: its token, position and the buffers it holds
/// between operations; whatever is left at the end goes back to the pool.
pub(super) struct Row<A> {
    pub(super) token: TokenId,
    pub(super) current: u64,
    pub(super) ngram_reads: Vec<Option<PendingNgramRows>>,
    pub(super) bundle: Option<A>,
    pub(super) mixed: Option<A>,
    pub(super) inject: Option<A>,
    pub(super) block: Option<A>,
    acc: Option<A>,
    /// The shared expert's input linears, enqueued by the routing operation.
    pub(super) shared: Vec<A>,
    pub(super) mix_group: Option<WeightGroupId>,
    pub(super) selection: Option<(Vec<usize>, Vec<f32>)>,
    hidden: u64,
    /// The shared expert group the routing operation already made resident.
    prepared: Option<WeightGroupId>,
    /// The mixer's input projections, computed for every row of the chunk at once.
    pub(super) pre: Vec<A>,
}

impl<A: DeviceAllocation> Row<A> {
    pub(super) const fn new(token: TokenId, current: u64) -> Self {
        Self {
            token,
            current,
            ngram_reads: Vec::new(),
            bundle: None,
            mixed: None,
            inject: None,
            block: None,
            acc: None,
            shared: Vec::new(),
            mix_group: None,
            selection: None,
            hidden: 0,
            prepared: None,
            pre: Vec::new(),
        }
    }

    pub(super) fn release_into(self, scratch: &mut Scratch<A>) {
        for a in [self.bundle, self.mixed, self.inject, self.block, self.acc]
            .into_iter()
            .flatten()
            .chain(self.shared)
            .chain(self.pre)
        {
            scratch.put(a);
        }
    }
}

/// What every row of one operation shares.
pub(super) struct Shared<'a> {
    pub(super) operations: &'a [Operation],
    pub(super) streams: u32,
    pub(super) precision: ActivationPrecision,
    pub(super) capacity: u64,
    /// More than one row: the mixers' output projections wait for `qwen4_rows_post`.
    pub(super) chunked: bool,
}

impl<B: ModelBackend> Runtime<B> {
    /// Runs operation `index` for one row; the language-model head returns the logits.
    pub(super) fn qwen4_row_op(
        &mut self,
        index: usize,
        shared_args: &Shared<'_>,
        layers: &mut [LayerState<B::Allocation>],
        scratch: &mut Scratch<B::Allocation>,
        row: &mut Row<B::Allocation>,
        measured: &mut TokenExecution,
    ) -> Result<Option<Vec<f32>>, RuntimeError> {
        let Shared {
            operations,
            streams,
            precision,
            capacity,
            chunked,
        } = *shared_args;
        let operation = &operations[index];
        let Row {
            token,
            current,
            ngram_reads,
            bundle,
            mixed,
            inject,
            block,
            acc,
            shared: shared_held,
            mix_group,
            selection,
            hidden,
            prepared,
            pre,
        } = row;
        let execution = ExecutionContext::new(
            ExecutionTraceId::new(0),
            *token,
            TokenPosition::new(*current),
        );
        let group = operation.required_weight_groups().next();
        let already = prepared.take();
        if !matches!(operation.kind(), OperationKind::Embedding) {
            for required in operation.required_weight_groups() {
                if already == Some(required) {
                    continue;
                }
                step!(self.qwen4_ensure(required, index, execution, measured));
            }
        }
        macro_rules! kernels {
            () => {
                Kernels::<B> {
                    plan: &self.plan,
                    store: &self.weights.device_store,
                    memory: &mut self.device_memory,
                    pool: &mut *scratch,
                    op: index,
                    precision,
                }
            };
        }
        match operation.kind() {
            OperationKind::Embedding => {
                let group = need(group)?;
                let (bytes, hidden_size, _, dtype) = step!(self.qwen4_embedding_row(group, *token));
                *hidden = hidden_size;
                let mut k = kernels!();
                *bundle = Some(step!(k.embed(&bytes, *hidden, u64::from(streams), dtype)));
            }
            OperationKind::NgramEmbedding { .. } => {
                let plan = need(operation.ngram_embedding())?;
                let group = need(group)?;
                let pending = need(ngram_reads.get_mut(index).and_then(Option::take))?;
                let rows = step!(self.ngram_rows(group, pending));
                let LayerState::Ngram { history, .. } = &mut layers[index] else {
                    return Err(RuntimeError::ForwardContract);
                };
                let mut k = kernels!();
                let rows = step!(k.upload(Site::Stream, &rows));
                let out = match bundle.as_ref() {
                    Some(streams_in) => k.ngram(group, plan, streams_in, &rows, history),
                    None => Err(RuntimeError::ForwardContract),
                };
                k.put(rows);
                let out = step!(out);
                if let Some(streams_in) = bundle.take() {
                    k.put(streams_in);
                }
                *bundle = Some(out);
            }
            OperationKind::StreamMix { .. } if mixed.is_some() => {}
            OperationKind::StreamMix { .. } => {
                let plan = need(operation.low_rank_hyper_connection())?;
                let group = need(group)?;
                let mut k = kernels!();
                let (out, coeff) = step!(k.mix(group, plan, need(bundle.as_ref())?));
                *mixed = Some(out);
                *inject = coeff;
                *mix_group = Some(group);
            }
            // `qwen4_rows_op` ran the recurrence of every row of a chunk.
            OperationKind::TokenMix { .. } if chunked => {}
            OperationKind::TokenMix { .. } => {
                let plan = need(operation.token_mix())?;
                let group = need(group)?;
                let LayerState::TokenMix { conv, recurrent } = &mut layers[index] else {
                    return Err(RuntimeError::ForwardContract);
                };
                let mut k = kernels!();
                *block = Some(step!(k.token_mix(
                    group,
                    plan,
                    need(mixed.as_ref())?,
                    std::mem::take(pre),
                    conv,
                    recurrent,
                    chunked
                )));
            }
            OperationKind::Attention { .. } => {
                let Some(AttentionPlan::Grouped(plan)) = operation.attention() else {
                    return Err(RuntimeError::ForwardContract);
                };
                let group = need(group)?;
                let LayerState::Attention {
                    keys,
                    values,
                    index: indexer,
                } = &mut layers[index]
                else {
                    return Err(RuntimeError::ForwardContract);
                };
                let mut k = kernels!();
                *block = Some(step!(k.attention(
                    group,
                    plan,
                    need(mixed.as_ref())?,
                    std::mem::take(pre),
                    keys,
                    values,
                    indexer,
                    capacity,
                    *current,
                    chunked
                )));
            }
            OperationKind::Routing { .. } if selection.is_some() => {}
            OperationKind::Routing { .. } => {
                let Some(RoutingPlan::Scored(plan)) = operation.routing() else {
                    return Err(RuntimeError::ForwardContract);
                };
                let group = need(group)?;
                // The shared expert of the next operation does not depend on the
                // routing, so its linears overlap the logits readback.
                let shared = match operations.get(index + 1) {
                    Some(next)
                        if shared_held.is_empty()
                            && matches!(next.kind(), OperationKind::SparseExperts { .. }) =>
                    {
                        next.required_weight_groups().next()
                    }
                    _ => None,
                };
                if let Some(shared) = shared {
                    step!(self.qwen4_ensure(shared, index + 1, execution, measured));
                    *prepared = Some(shared);
                }
                let mut k = kernels!();
                let (logits, linears) =
                    step!(k.router_logits(group, need(mixed.as_ref())?, shared));
                if shared.is_some() {
                    *shared_held = linears;
                }
                if logits.len() != plan.candidates().len() {
                    return Err(RuntimeError::ForwardContract);
                }
                *selection = Some(select_experts(&logits, plan.top_k()));
            }
            OperationKind::SparseExperts { .. } => {
                let shared = need(group)?;
                let routed = need(operation.routed_weight_groups())?;
                let candidates: Vec<WeightGroupId> = routed.candidates().collect();
                let (ids, weights) = need(selection.take())?;
                let mut order: Vec<usize> = (0..ids.len()).collect();
                order.sort_by_key(|i| ids[*i]);
                let mut chosen = Vec::new();
                for i in &order {
                    chosen.push((need(candidates.get(ids[*i]).copied())?, weights[*i]));
                }
                self.weights
                    .protect_weight_groups(chosen.iter().map(|(g, _)| *g).chain([shared]));
                let x = need(mixed.as_ref())?;
                measured.summary.expert_execution_attempted = true;
                measured.summary.selected_expert_count += chosen.len() as u64;
                let fused = {
                    let k = kernels!();
                    chosen.iter().all(|(group, _)| k.is_packed_expert(*group))
                };
                if fused {
                    for (expert, _) in &chosen {
                        step!(self.qwen4_expert_resident(expert, index, execution, measured));
                    }
                    let mut k = kernels!();
                    *acc = Some(step!(k.packed_experts(&chosen, x)));
                    measured.summary.executed_expert_count += chosen.len() as u64;
                } else {
                    {
                        let mut k = kernels!();
                        *acc = Some(step!(k.zeros(Site::Expert, *hidden * 4)));
                    }
                    for (expert, weight) in chosen {
                        step!(self.qwen4_expert_resident(&expert, index, execution, measured));
                        let mut k = kernels!();
                        step!(k.expert(expert, x, weight, need(acc.as_mut())?));
                        measured.summary.executed_expert_count += 1;
                    }
                }
                let mut k = kernels!();
                let mut linears = std::mem::take(shared_held);
                if linears.is_empty() {
                    linears = step!(k.shared_linears(shared, x));
                }
                let out = step!(k.shared_expert(shared, linears, need(acc.as_ref())?));
                if let Some(spent) = acc.take() {
                    k.put(spent);
                }
                *block = Some(out);
            }
            OperationKind::StreamCombine { .. } => {
                let plan = need(operation.low_rank_hyper_connection())?;
                let mut k = kernels!();
                let norm =
                    step!(k.weight(need(*mix_group)?, TensorRole::HyperConnectionNormalization));
                let out = match (bundle.as_ref(), block.as_ref(), inject.as_ref()) {
                    (Some(streams_in), Some(block_in), Some(inject_in)) => {
                        step!(k.combine(plan, norm.dtype, streams_in, block_in, inject_in))
                    }
                    _ => return Err(RuntimeError::ForwardContract),
                };
                for spent in [bundle.take(), block.take(), inject.take(), mixed.take()]
                    .into_iter()
                    .flatten()
                {
                    k.put(spent);
                }
                *bundle = Some(out);
            }
            OperationKind::StreamCollapse => {
                let plan = need(operation.low_rank_hyper_connection())?;
                let group = need(group)?;
                let mut k = kernels!();
                let collapsed = step!(k.collapse(group, plan, need(bundle.as_ref())?));
                if let Some(streams_in) = bundle.take() {
                    k.put(streams_in);
                }
                *mixed = Some(collapsed);
            }
            OperationKind::LanguageModelHead => {
                let group = need(group)?;
                let mut k = kernels!();
                let logits = step!(k.lm_head(group, need(mixed.as_ref())?, *hidden));
                if let Some(last) = mixed.take() {
                    k.put(last);
                }
                return Ok(Some(logits));
            }
            _ => {
                return Err(RuntimeError::UnsupportedOperation {
                    operation: index,
                    kind: operation.kind().clone(),
                });
            }
        }
        Ok(None)
    }
}

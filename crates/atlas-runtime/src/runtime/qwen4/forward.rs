use std::sync::Arc;
use std::time::Instant;

use atlas_backend::{DeviceAllocation, ModelBackend};
use atlas_core::{
    AttentionPlan, ExecutionContext, ExecutionTraceId, OperationKind, RoutingPlan, TensorRole,
    TokenId, TokenPosition, WeightGroupId,
};

use super::kernels::{Kernels, Site, step};
use super::lifecycle::need;
use super::moe::select_experts;
use super::state::{LayerState, Qwen4State, Scratch};
use crate::observability::add_elapsed;
use crate::runtime::weight_eviction::Tier;
use crate::{
    PreparationMeasurements, Qwen4StateMismatch, Runtime, RuntimeError, TokenExecution,
    WeightSource,
};

/// Buffers one token holds between operations; whatever is left when the
/// token ends goes back to the scratch pool.
struct Live<A> {
    bundle: Option<A>,
    mixed: Option<A>,
    inject: Option<A>,
    block: Option<A>,
    acc: Option<A>,
    /// The shared expert's input linears, enqueued by the routing operation.
    shared: Vec<A>,
}

impl<A> Default for Live<A> {
    fn default() -> Self {
        Self {
            bundle: None,
            mixed: None,
            inject: None,
            block: None,
            acc: None,
            shared: Vec::new(),
        }
    }
}

impl<A: DeviceAllocation> Live<A> {
    fn release_into(self, scratch: &mut Scratch<A>) {
        for a in [self.bundle, self.mixed, self.inject, self.block, self.acc]
            .into_iter()
            .flatten()
            .chain(self.shared)
        {
            scratch.put(a);
        }
    }
}

impl<B: ModelBackend> Runtime<B> {
    /// Makes `group` device resident and records the tier it came from and
    /// the movement and timing of the preparation on `measured`.
    fn qwen4_ensure(
        &mut self,
        group: WeightGroupId,
        operation: usize,
        execution: ExecutionContext,
        measured: &mut TokenExecution,
    ) -> Result<(), RuntimeError> {
        let started = Instant::now();
        let source = if self.weights.device_store.group(group).is_some() {
            WeightSource::DeviceResidentHit
        } else if self.weights.host_store.group(group).is_some() {
            WeightSource::HostResidentHit
        } else {
            WeightSource::StorageLoad
        };
        let mut measurements = PreparationMeasurements::default();
        let mut result = Ok(());
        if source != WeightSource::DeviceResidentHit {
            result = self
                .ensure_weight_group(Tier::Host, group, operation, execution, &mut measurements)
                .map(|_| ());
        }
        if result.is_ok() {
            result = self
                .ensure_weight_group(Tier::Device, group, operation, execution, &mut measurements)
                .map(|_| ());
        }
        add_elapsed(
            &mut measurements.preparation_nanoseconds,
            started,
            &mut measurements.measurement_saturated,
        );
        measured.record_preparation(measurements);
        if result.is_ok() {
            measured.hit(source);
        }
        result
    }

    /// Makes one chosen routed expert device resident, counting a hit when
    /// the routed weights already sit on the device.
    fn qwen4_expert_resident(
        &mut self,
        expert: &WeightGroupId,
        operation: usize,
        execution: ExecutionContext,
        measured: &mut TokenExecution,
    ) -> Result<(), RuntimeError> {
        if self.weights.routed_resident() && self.weights.device_store.group(*expert).is_some() {
            measured.hit(WeightSource::DeviceResidentHit);
            return Ok(());
        }
        self.qwen4_ensure(*expert, operation, execution, measured)
    }

    /// The checkpoint bytes of the embedding row of `token` and the table
    /// geometry `(row bytes, vocabulary, dtype)`.
    fn qwen4_embedding_row(
        &self,
        group: WeightGroupId,
        token: TokenId,
    ) -> Result<(Vec<u8>, u64, u64, atlas_core::StoredDType), RuntimeError> {
        let expected = need(self.weights.expected_groups.get(&group))?;
        let tensor = need(expected.tensors.first())?;
        let (vocabulary, hidden) = match tensor.shape.as_slice() {
            [vocabulary, hidden] => (*vocabulary, *hidden),
            _ => return Err(RuntimeError::ForwardContract),
        };
        if token.value() >= vocabulary {
            return Err(RuntimeError::EmbeddingTokenOutOfBounds { token, vocabulary });
        }
        let row_bytes = tensor.byte_len / vocabulary;
        let offset = tensor.byte_offset + token.value() * row_bytes;
        match self.payloads.checkpoint.read_tensor_range_exact(
            &tensor.logical_name,
            tensor.tensor_byte_len,
            offset,
            row_bytes,
        ) {
            Ok(row) => Ok((row, hidden, vocabulary, tensor.stored_dtype)),
            Err(source) => Err(RuntimeError::Checkpoint {
                group,
                tensor: tensor.id,
                source,
            }),
        }
    }

    /// Runs one token through the plan on `state` and returns the next-token
    /// logits. `position` must equal `state.position()`; the state advances
    /// only on success. After an error the state must be discarded.
    pub fn run_qwen4_token(
        &mut self,
        token: TokenId,
        position: TokenPosition,
        state: &mut Qwen4State<B::Allocation>,
    ) -> Result<Vec<f32>, RuntimeError> {
        let execution = ExecutionContext::new(ExecutionTraceId::new(0), token, position);
        self.run_qwen4_token_measured(token, position, state, &mut TokenExecution::new(execution))
    }

    /// `run_qwen4_token` that records the weight movement and timing of the
    /// token's group preparation on `measured`. Buffers taken for the token
    /// return to the state's pool on every exit.
    pub(crate) fn run_qwen4_token_measured(
        &mut self,
        token: TokenId,
        position: TokenPosition,
        state: &mut Qwen4State<B::Allocation>,
        measured: &mut TokenExecution,
    ) -> Result<Vec<f32>, RuntimeError> {
        let operations = self.plan.operations().len();
        if state.layers.len() != operations {
            return Err(RuntimeError::Qwen4StateMismatch(Qwen4StateMismatch {
                layers: state.layers.len(),
                operations,
            }));
        }
        if position.value() != state.position || state.position >= state.capacity {
            return Err(RuntimeError::ForwardContract);
        }
        let mut live = Live::default();
        let result = self.qwen4_forward(token, position, state, measured, &mut live);
        live.release_into(&mut state.scratch);
        result
    }

    fn qwen4_forward(
        &mut self,
        token: TokenId,
        position: TokenPosition,
        state: &mut Qwen4State<B::Allocation>,
        measured: &mut TokenExecution,
        live: &mut Live<B::Allocation>,
    ) -> Result<Vec<f32>, RuntimeError> {
        let execution = ExecutionContext::new(ExecutionTraceId::new(0), token, position);
        let precision = self.plan.activation_precision();
        let plan = Arc::clone(&self.plan);
        let operations = plan.operations();
        let streams = need(
            operations
                .iter()
                .find_map(|operation| operation.low_rank_hyper_connection()),
        )?
        .streams();
        let capacity = state.capacity;
        let current = state.position;
        let Qwen4State {
            layers, scratch, ..
        } = &mut *state;
        let Live {
            bundle,
            mixed,
            inject,
            block,
            acc,
            shared: shared_held,
        } = live;
        let mut ngram_reads = step!(self.start_ngram_reads(operations, layers, token));
        let mut mix_group: Option<WeightGroupId> = None;
        let mut selection: Option<(Vec<usize>, Vec<f32>)> = None;
        let mut hidden = 0_u64;
        // The shared expert group the routing operation already made resident.
        let mut prepared: Option<WeightGroupId> = None;
        for (index, operation) in operations.iter().enumerate() {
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
                    let (row, hidden_size, _, dtype) =
                        step!(self.qwen4_embedding_row(group, token));
                    hidden = hidden_size;
                    let mut k = kernels!();
                    *bundle = Some(step!(k.embed(&row, hidden, u64::from(streams), dtype)));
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
                OperationKind::StreamMix { .. } => {
                    let plan = need(operation.low_rank_hyper_connection())?;
                    let group = need(group)?;
                    let mut k = kernels!();
                    let (out, coeff) = step!(k.mix(group, plan, need(bundle.as_ref())?));
                    *mixed = Some(out);
                    *inject = coeff;
                    mix_group = Some(group);
                }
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
                        conv,
                        recurrent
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
                        keys,
                        values,
                        indexer,
                        capacity,
                        current
                    )));
                }
                OperationKind::Routing { .. } => {
                    let Some(RoutingPlan::Scored(plan)) = operation.routing() else {
                        return Err(RuntimeError::ForwardContract);
                    };
                    let group = need(group)?;
                    // The shared expert of the next operation does not depend on the
                    // routing, so its linears overlap the logits readback.
                    let shared = match operations.get(index + 1) {
                        Some(next)
                            if matches!(next.kind(), OperationKind::SparseExperts { .. }) =>
                        {
                            next.required_weight_groups().next()
                        }
                        _ => None,
                    };
                    if let Some(shared) = shared {
                        step!(self.qwen4_ensure(shared, index + 1, execution, measured));
                        prepared = Some(shared);
                    }
                    let mut k = kernels!();
                    let (logits, linears) =
                        step!(k.router_logits(group, need(mixed.as_ref())?, shared));
                    *shared_held = linears;
                    if logits.len() != plan.candidates().len() {
                        return Err(RuntimeError::ForwardContract);
                    }
                    selection = Some(select_experts(&logits, plan.top_k()));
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
                            *acc = Some(step!(k.zeros(Site::Expert, hidden * 4)));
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
                        step!(k.weight(need(mix_group)?, TensorRole::HyperConnectionNormalization));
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
                    let logits = step!(k.lm_head(group, need(mixed.as_ref())?, hidden));
                    if let Some(last) = mixed.take() {
                        k.put(last);
                    }
                    state.position += 1;
                    return Ok(logits);
                }
                _ => {
                    return Err(RuntimeError::UnsupportedOperation {
                        operation: index,
                        kind: operation.kind().clone(),
                    });
                }
            }
        }
        Err(RuntimeError::ForwardContract)
    }
}

use std::ops::Range;
use std::sync::Arc;
use std::time::Instant;

use atlas_backend::ModelBackend;
use atlas_core::{
    ExecutionContext, ExecutionTraceId, Operation, OperationKind, StoredDType, TensorId, TokenId,
    TokenPosition, WeightGroupId,
};

use super::gather::Picked;
use super::kernels::step;
use super::lifecycle::need;
use super::reads::Reads;
use super::row::{Lane, Row, Shared};
use super::split::{Qwen4Split, copy_pieces, in_place};
use super::state::{Qwen4State, Scratch};
use crate::observability::add_elapsed;
use crate::runtime::payload_readers::ReadJob;
use crate::runtime::weight_eviction::Tier;
use crate::{
    PreparationMeasurements, Qwen4StateMismatch, Runtime, RuntimeError, TokenExecution,
    WeightSource,
};

/// An embedding row read queued at the start of the step, with what the
/// embedding operation needs from the table.
pub(super) struct PendingEmbedding {
    reads: Reads,
    group: WeightGroupId,
    tensor: TensorId,
    hidden: u64,
    dtype: StoredDType,
}

impl<B: ModelBackend> Runtime<B> {
    /// Makes `group` device resident and records the tier it came from and
    /// the movement and timing of the preparation on `measured`.
    pub(super) fn qwen4_ensure(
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
    pub(super) fn qwen4_expert_resident(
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

    /// The read of the embedding row of `token` and the table geometry.
    fn embedding_job(
        &self,
        group: WeightGroupId,
        token: TokenId,
    ) -> Result<(ReadJob, TensorId, u64, StoredDType), RuntimeError> {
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
        let job = ReadJob {
            name: tensor.logical_name.clone(),
            tensor_byte_len: tensor.tensor_byte_len,
            byte_offset: tensor.byte_offset + token.value() * row_bytes,
            byte_len: row_bytes,
            shape: vec![1, hidden],
            buffer: None,
        };
        Ok((job, tensor.id, hidden, tensor.stored_dtype))
    }

    /// The checkpoint bytes of the embedding row of `token` and the table
    /// geometry `(row bytes, hidden, vocabulary, dtype)`.
    pub(super) fn qwen4_embedding_row(
        &self,
        group: WeightGroupId,
        token: TokenId,
    ) -> Result<(Vec<u8>, u64, StoredDType), RuntimeError> {
        let (job, tensor, hidden, dtype) = self.embedding_job(group, token)?;
        match self.payloads.checkpoint.read_tensor_range_exact(
            &job.name,
            job.tensor_byte_len,
            job.byte_offset,
            job.byte_len,
        ) {
            Ok(row) => Ok((row, hidden, dtype)),
            Err(source) => Err(RuntimeError::Checkpoint {
                group,
                tensor,
                source,
            }),
        }
    }

    /// Queues the embedding row read of `token`; `None` when the row cannot be
    /// described, which the synchronous read then reports.
    fn start_embedding_read(
        &mut self,
        operations: &[Operation],
        token: TokenId,
    ) -> Option<PendingEmbedding> {
        let group = operations
            .iter()
            .find(|operation| matches!(operation.kind(), OperationKind::Embedding))?
            .required_weight_groups()
            .next()?;
        let (job, tensor, hidden, dtype) = self.embedding_job(group, token).ok()?;
        let reads = Reads::start(&mut self.payloads.readers, vec![job]);
        Some(PendingEmbedding {
            reads,
            group,
            tensor,
            hidden,
            dtype,
        })
    }

    /// The embedding row bytes, hidden size and dtype of a queued read.
    pub(super) fn embedding_wait(
        &self,
        pending: PendingEmbedding,
    ) -> Result<(Vec<u8>, u64, StoredDType), RuntimeError> {
        let PendingEmbedding {
            reads,
            group,
            tensor,
            hidden,
            dtype,
        } = pending;
        let mut rows = reads.wait(&self.payloads.checkpoint, 1, |_, source| {
            RuntimeError::Checkpoint {
                group,
                tensor,
                source,
            }
        })?;
        Ok((need(rows.pop())?, hidden, dtype))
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
        self.qwen4_walk(&[token], position, state, measured, None)
    }

    /// A prompt token whose logits are not needed: stops after the last state-carrying operation.
    pub fn run_qwen4_prompt_token(
        &mut self,
        token: TokenId,
        position: TokenPosition,
        state: &mut Qwen4State<B::Allocation>,
    ) -> Result<(), RuntimeError> {
        self.run_qwen4_prompt_chunk(&[token], position, state)
    }

    /// Prompt tokens at `position..` whose logits are not needed, walked
    /// through the plan together: each operation runs for every row in order
    /// before the next operation starts. Equal to `run_qwen4_prompt_token`
    /// per token, bit for bit.
    pub fn run_qwen4_prompt_chunk(
        &mut self,
        tokens: &[TokenId],
        position: TokenPosition,
        state: &mut Qwen4State<B::Allocation>,
    ) -> Result<(), RuntimeError> {
        let stop = Some(self.last_state_operation()? + 1);
        let token = *need(tokens.first())?;
        let execution = ExecutionContext::new(ExecutionTraceId::new(0), token, position);
        let mut measured = TokenExecution::new(execution);
        self.qwen4_walk(tokens, position, state, &mut measured, stop)
            .map(|_| ())
    }

    /// The index of the last operation that carries state between tokens.
    pub(super) fn last_state_operation(&self) -> Result<usize, RuntimeError> {
        let last = self.plan.operations().iter().rposition(|operation| {
            matches!(
                operation.kind(),
                OperationKind::TokenMix { .. }
                    | OperationKind::Attention { .. }
                    | OperationKind::NgramEmbedding { .. }
            )
        });
        last.ok_or(RuntimeError::ForwardContract)
    }

    fn qwen4_walk(
        &mut self,
        tokens: &[TokenId],
        position: TokenPosition,
        state: &mut Qwen4State<B::Allocation>,
        measured: &mut TokenExecution,
        stop: Option<usize>,
    ) -> Result<Vec<f32>, RuntimeError> {
        match self.qwen4_walk_picked(tokens, position, state, measured, stop, false)? {
            Picked::Logits(mut logits) => Ok(logits.pop().unwrap_or_default()),
            Picked::Picks(_) => Err(RuntimeError::ForwardContract),
        }
    }

    /// `qwen4_walk` that, with `greedy`, returns the greedy picks of several
    /// rows when their logits stay on the device, else every row's logits.
    pub(super) fn qwen4_walk_picked(
        &mut self,
        tokens: &[TokenId],
        position: TokenPosition,
        state: &mut Qwen4State<B::Allocation>,
        measured: &mut TokenExecution,
        stop: Option<usize>,
        greedy: bool,
    ) -> Result<Picked, RuntimeError> {
        self.qwen4_walk_kept(
            tokens,
            position,
            state,
            measured,
            (stop, greedy, false),
            None,
        )
        .map(|(picked, _)| picked)
    }

    /// `qwen4_walk_picked` that, with `keep`, also returns every row's streams
    /// entering the trunk's stream collapse, in row order; the caller owns
    /// them. A walk that stops before the collapse keeps none. With `split`
    /// the in-place pieces are copied there after the first row.
    pub(super) fn qwen4_walk_kept(
        &mut self,
        tokens: &[TokenId],
        position: TokenPosition,
        state: &mut Qwen4State<B::Allocation>,
        measured: &mut TokenExecution,
        (stop, greedy, keep): (Option<usize>, bool, bool),
        split: Option<&mut Qwen4Split<B::Allocation>>,
    ) -> Result<(Picked, Vec<B::Allocation>), RuntimeError> {
        self.check_qwen4_layers(state)?;
        let count = u64::try_from(tokens.len()).map_err(|_| RuntimeError::ForwardContract)?;
        let end = state.position.checked_add(count);
        if tokens.is_empty()
            || position.value() != state.position
            || end.is_none_or(|end| end > state.capacity)
        {
            return Err(RuntimeError::ForwardContract);
        }
        let mut rows: Vec<Row<B::Allocation>> = (state.position..)
            .zip(tokens)
            .map(|(current, token)| {
                let mut row = Row::new(*token, current, 0);
                row.keep = keep;
                row
            })
            .collect();
        let Qwen4State {
            capacity,
            layers,
            scratch,
            ..
        } = &mut *state;
        let mut lanes = [Lane {
            layers,
            capacity: *capacity,
            split: split.map(|split| split.pieces.as_mut_slice()),
        }];
        let result = self.qwen4_rows_picked(&mut rows, &mut lanes, scratch, measured, stop, greedy);
        let mut kept = Vec::new();
        for mut row in rows {
            if let Some(streams) = row.kept.take() {
                kept.push(streams);
            }
            row.release_into(&mut state.scratch);
        }
        match result {
            Ok(picked) => {
                state.position += count;
                Ok((picked, kept))
            }
            Err(error) => {
                for streams in kept {
                    state.scratch.put(streams);
                }
                Err(error)
            }
        }
    }

    /// Refuses a state whose layers do not cover the plan: the trunk, and the
    /// draft head too when the state carries it.
    pub(super) fn check_qwen4_layers(
        &self,
        state: &Qwen4State<B::Allocation>,
    ) -> Result<(), RuntimeError> {
        let operations = match state.draft_position {
            Some(_) => self.plan.walk_operations().len(),
            None => self.plan.operations().len(),
        };
        if state.layers.len() != operations {
            return Err(RuntimeError::Qwen4StateMismatch(Qwen4StateMismatch {
                layers: state.layers.len(),
                operations,
            }));
        }
        Ok(())
    }

    /// Runs every row through the trunk's operations before `stop` (all of
    /// them when `None`); rows read and write their own lane's state, in row
    /// order, and each row that reaches the language-model head returns its
    /// logits; with `greedy`, several rows may leave them on the device and
    /// return their greedy picks instead.
    pub(super) fn qwen4_rows_picked(
        &mut self,
        rows: &mut [Row<B::Allocation>],
        lanes: &mut [Lane<'_, B::Allocation>],
        scratch: &mut Scratch<B::Allocation>,
        measured: &mut TokenExecution,
        stop: Option<usize>,
        greedy: bool,
    ) -> Result<Picked, RuntimeError> {
        let end = stop
            .unwrap_or(self.plan.trunk_len())
            .min(self.plan.trunk_len());
        self.qwen4_rows_span(
            rows,
            lanes,
            scratch,
            measured,
            0..end,
            stop.is_some(),
            greedy,
        )
    }

    /// Runs every row through the operations of `span`, indexed over the
    /// whole walk (trunk then draft head); a span that ends before a
    /// language-model head is `stopped` and returns no logits.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn qwen4_rows_span(
        &mut self,
        rows: &mut [Row<B::Allocation>],
        lanes: &mut [Lane<'_, B::Allocation>],
        scratch: &mut Scratch<B::Allocation>,
        measured: &mut TokenExecution,
        span: Range<usize>,
        stopped: bool,
        greedy: bool,
    ) -> Result<Picked, RuntimeError> {
        // Router logits a stopped or failed walk left for its experts operation.
        if let Some((stale, _)) = scratch.routed.take() {
            scratch.put(stale);
        }
        let plan = Arc::clone(&self.plan);
        let operations = plan.walk_operations();
        let streams = need(
            operations
                .iter()
                .find_map(|operation| operation.low_rank_hyper_connection()),
        )?
        .streams();
        let shared = Shared {
            operations,
            streams,
            precision: plan.activation_precision(),
            capacity: 0,
            chunked: rows.len() > 1,
        };
        for row in rows.iter_mut() {
            row.embedding_read = self.start_embedding_read(operations, row.token);
        }
        if span.start == 0 {
            for row in rows.iter_mut() {
                let lane = lanes
                    .get_mut(row.stream)
                    .ok_or(RuntimeError::ForwardContract)?;
                row.ngram_reads =
                    step!(self.start_ngram_reads(plan.operations(), lane.layers, row.token));
            }
        }
        if span.end > operations.len() {
            return Err(RuntimeError::ForwardContract);
        }
        for index in span {
            let operation = &operations[index];
            let rows_head = rows.len() > 1 || (greedy && index >= self.plan.trunk_len());
            if rows_head && matches!(operation.kind(), OperationKind::LanguageModelHead) {
                return self.qwen4_rows_head(index, &shared, scratch, rows, measured, greedy);
            }
            step!(self.qwen4_rows_op(index, &shared, lanes, scratch, rows, measured));
            step!(self.qwen4_rows_ngram(index, &shared, lanes, scratch, rows, measured));
            step!(self.qwen4_rows_experts(index, &shared, scratch, rows, measured));
            step!(self.qwen4_rows_tail(index, &shared, scratch, rows));
            let mut logits = Vec::new();
            for (number, row) in rows.iter_mut().enumerate() {
                let lane = lanes
                    .get_mut(row.stream)
                    .ok_or(RuntimeError::ForwardContract)?;
                let shared = Shared {
                    capacity: lane.capacity,
                    ..shared
                };
                let layers = &mut *lane.layers;
                if let Some(out) =
                    step!(self.qwen4_row_op(index, &shared, layers, scratch, row, measured))
                {
                    logits.push(out);
                }
                if number == 0
                    && matches!(operation.kind(), OperationKind::NgramEmbedding { .. })
                    && let Some(split) = lane.split.as_deref_mut()
                {
                    let layer = layers.get_mut(index).ok_or(RuntimeError::ForwardContract)?;
                    let copies = split.get_mut(index).ok_or(RuntimeError::ForwardContract)?;
                    step!(copy_pieces(
                        &mut self.device_memory,
                        in_place(layer),
                        copies
                    ));
                }
            }
            step!(self.qwen4_rows_post(index, &shared, scratch, rows));
            if !logits.is_empty() {
                return Ok(Picked::Logits(logits));
            }
        }
        match stopped {
            true => Ok(Picked::Logits(Vec::new())),
            false => Err(RuntimeError::ForwardContract),
        }
    }
}

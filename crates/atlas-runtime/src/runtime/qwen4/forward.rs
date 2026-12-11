use std::sync::Arc;
use std::time::Instant;

use atlas_backend::ModelBackend;
use atlas_core::{
    ExecutionContext, ExecutionTraceId, OperationKind, TokenId, TokenPosition, WeightGroupId,
};

use super::kernels::step;
use super::lifecycle::need;
use super::row::{Row, Shared};
use super::state::Qwen4State;
use crate::observability::add_elapsed;
use crate::runtime::weight_eviction::Tier;
use crate::{
    PreparationMeasurements, Qwen4StateMismatch, Runtime, RuntimeError, TokenExecution,
    WeightSource,
};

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

    /// The checkpoint bytes of the embedding row of `token` and the table
    /// geometry `(row bytes, vocabulary, dtype)`.
    pub(super) fn qwen4_embedding_row(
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
        let last = self.plan.operations().iter().rposition(|operation| {
            matches!(
                operation.kind(),
                OperationKind::TokenMix { .. }
                    | OperationKind::Attention { .. }
                    | OperationKind::NgramEmbedding { .. }
            )
        });
        let stop = Some(last.ok_or(RuntimeError::ForwardContract)? + 1);
        let token = *need(tokens.first())?;
        let execution = ExecutionContext::new(ExecutionTraceId::new(0), token, position);
        let mut measured = TokenExecution::new(execution);
        self.qwen4_walk(tokens, position, state, &mut measured, stop)
            .map(|_| ())
    }

    fn qwen4_walk(
        &mut self,
        tokens: &[TokenId],
        position: TokenPosition,
        state: &mut Qwen4State<B::Allocation>,
        measured: &mut TokenExecution,
        stop: Option<usize>,
    ) -> Result<Vec<f32>, RuntimeError> {
        let operations = self.plan.operations().len();
        if state.layers.len() != operations {
            return Err(RuntimeError::Qwen4StateMismatch(Qwen4StateMismatch {
                layers: state.layers.len(),
                operations,
            }));
        }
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
            .map(|(current, token)| Row::new(*token, current))
            .collect();
        let result = self.qwen4_rows(&mut rows, state, measured, stop);
        for row in rows {
            row.release_into(&mut state.scratch);
        }
        if result.is_ok() {
            state.position += count;
        }
        result
    }

    fn qwen4_rows(
        &mut self,
        rows: &mut [Row<B::Allocation>],
        state: &mut Qwen4State<B::Allocation>,
        measured: &mut TokenExecution,
        stop: Option<usize>,
    ) -> Result<Vec<f32>, RuntimeError> {
        let plan = Arc::clone(&self.plan);
        let operations = plan.operations();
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
            capacity: state.capacity,
            chunked: rows.len() > 1,
        };
        let Qwen4State {
            layers, scratch, ..
        } = &mut *state;
        for row in rows.iter_mut() {
            row.ngram_reads = step!(self.start_ngram_reads(operations, layers, row.token));
        }
        for index in 0..stop.unwrap_or(operations.len()) {
            step!(self.qwen4_rows_op(index, &shared, layers, scratch, rows, measured));
            let mut logits = None;
            for row in rows.iter_mut() {
                logits = step!(self.qwen4_row_op(index, &shared, layers, scratch, row, measured));
            }
            step!(self.qwen4_rows_post(index, &shared, scratch, rows));
            if let Some(logits) = logits {
                return Ok(logits);
            }
        }
        match stop {
            Some(_) => Ok(Vec::new()),
            None => Err(RuntimeError::ForwardContract),
        }
    }
}

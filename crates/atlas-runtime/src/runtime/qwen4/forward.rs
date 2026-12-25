use std::ops::Range;
use std::sync::Arc;
use std::time::Instant;

use atlas_backend::ModelBackend;
use atlas_core::{
    ExecutionContext, ExecutionTraceId, OperationKind, TokenId, TokenPosition, WeightGroupId,
};

use super::gather::{Pick, Picked};
use super::kernels::step;
use super::lifecycle::need;
use super::row::{Lane, Row, Shared};
use super::split::{Qwen4Split, snap_ngram};
use super::state::{Qwen4State, Scratch};
use super::streams::picked_token;
use crate::observability::add_elapsed;
use crate::runtime::weight_eviction::Tier;
use crate::select_next_token;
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

    /// `run_qwen4_token_measured` that returns only the token `select_next_token` picks from
    /// the logits, error included, and its logit; the device picks where the weights allow.
    pub(crate) fn run_qwen4_token_greedy(
        &mut self,
        token: TokenId,
        position: TokenPosition,
        state: &mut Qwen4State<B::Allocation>,
        measured: &mut TokenExecution,
    ) -> Result<(TokenId, f32), RuntimeError> {
        match self.qwen4_walk_picked(&[token], position, state, measured, None, Pick::Greedy)? {
            Picked::Picks(picks) => {
                let (pick, logit) = need(picks.into_iter().next())?;
                picked_token(pick).map(|token| (token, logit))
            }
            Picked::Logits(mut logits) => {
                let logits = need(logits.pop())?;
                let token = select_next_token(&logits)?;
                let index = usize::try_from(token.value()).ok();
                let logit = need(index.and_then(|index| logits.get(index)))?;
                Ok((token, *logit))
            }
            Picked::Tops(_) | Picked::Each(_) => Err(RuntimeError::ForwardContract),
        }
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
    /// per token, bit for bit, in `Precise` arithmetic; in `Fast` the bits
    /// depend on the chunk's size.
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
        self.with_prompt_arithmetic(|runtime| {
            runtime.qwen4_walk(tokens, position, state, &mut measured, stop)
        })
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
        match self.qwen4_walk_picked(tokens, position, state, measured, stop, Pick::Logits)? {
            Picked::Logits(mut logits) => Ok(logits.pop().unwrap_or_default()),
            Picked::Picks(_) | Picked::Tops(_) | Picked::Each(_) => {
                Err(RuntimeError::ForwardContract)
            }
        }
    }

    /// `qwen4_walk` that, with `Pick::Greedy`, returns the greedy picks of the
    /// rows when their logits stay on the device, else every row's logits.
    pub(super) fn qwen4_walk_picked(
        &mut self,
        tokens: &[TokenId],
        position: TokenPosition,
        state: &mut Qwen4State<B::Allocation>,
        measured: &mut TokenExecution,
        stop: Option<usize>,
        pick: Pick,
    ) -> Result<Picked, RuntimeError> {
        self.qwen4_walk_kept(tokens, position, state, measured, (stop, pick, false), None)
            .map(|(picked, _)| picked)
    }

    /// `qwen4_walk_picked` that, with `keep`, also returns every row's streams
    /// entering the trunk's stream collapse, in row order; the caller owns
    /// them. A walk that stops before the collapse keeps none. With `split`
    /// the in-place pieces are copied there after every row but the last.
    pub(super) fn qwen4_walk_kept(
        &mut self,
        tokens: &[TokenId],
        position: TokenPosition,
        state: &mut Qwen4State<B::Allocation>,
        measured: &mut TokenExecution,
        (stop, pick, keep): (Option<usize>, Pick, bool),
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
        let result = self.qwen4_rows_picked(&mut rows, &mut lanes, scratch, measured, stop, pick);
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
    /// logits; with `Pick::Greedy`, the rows may leave them on the device and
    /// return their greedy picks instead, with `Pick::Each` those that want a token.
    pub(super) fn qwen4_rows_picked(
        &mut self,
        rows: &mut [Row<B::Allocation>],
        lanes: &mut [Lane<'_, B::Allocation>],
        scratch: &mut Scratch<B::Allocation>,
        measured: &mut TokenExecution,
        stop: Option<usize>,
        pick: Pick,
    ) -> Result<Picked, RuntimeError> {
        let end = stop
            .unwrap_or(self.plan.trunk_len())
            .min(self.plan.trunk_len());
        self.qwen4_rows_span(rows, lanes, scratch, measured, 0..end, stop.is_some(), pick)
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
        pick: Pick,
    ) -> Result<Picked, RuntimeError> {
        // Router logits a stopped or failed walk left for its experts operation.
        if let Some((stale, _)) = scratch.routed.take() {
            scratch.put(stale);
        }
        scratch.deferred = false;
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
        // Several rows of one sequence that stop before the head; decode steps embed row by row.
        let prompt_chunk = stopped && lanes.len() == 1 && rows.len() > 1;
        for index in span {
            let operation = &operations[index];
            let rows_head = rows.len() > 1 || pick == Pick::Greedy;
            if rows_head && matches!(operation.kind(), OperationKind::LanguageModelHead) {
                return self.qwen4_rows_head(index, &shared, scratch, rows, measured, pick);
            }
            if prompt_chunk {
                step!(self.qwen4_rows_embed(index, &shared, scratch, rows));
            }
            step!(self.qwen4_rows_op(index, &shared, lanes, scratch, rows, measured));
            step!(self.qwen4_rows_ngram(index, &shared, lanes, scratch, rows, measured));
            step!(self.qwen4_rows_experts(index, &shared, scratch, rows, measured));
            step!(self.qwen4_rows_tail(index, &shared, scratch, rows));
            let (mut logits, total) = (Vec::new(), rows.len());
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
                if matches!(operation.kind(), OperationKind::NgramEmbedding { .. }) {
                    let (memory, split) = (&mut self.device_memory, lane.split.as_deref_mut());
                    step!(snap_ngram(memory, layers, split, index, (number, total)));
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

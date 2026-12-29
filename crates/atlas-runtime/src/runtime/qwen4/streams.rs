//! Several Qwen4 sequences decoded together: one walk of the plan per step
//! carries one token of every sequence that still runs.

use atlas_backend::GreedyPick;
use atlas_backend::{DeviceAllocation, ModelBackend};
use atlas_core::{ExecutionContext, ExecutionTraceId, KvCacheId, TokenId, TokenPosition};

use super::gather::{Pick, Picked};
use super::kernels::Site;
use super::row::{Lane, Row};
use super::state::{Qwen4State, Scratch};
use crate::{
    GenerationError, HostAttentionError, Runtime, RuntimeError, TokenExecution, select_next_token,
};

/// What a batched step returns for one sequence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamWants {
    /// Nothing; the row skips the language-model head.
    Nothing,
    /// The token `select_next_token` picks from the logits, which may stay on the device.
    Token,
    /// The logits, on the host.
    Logits,
}

/// What a batched step returned for one sequence, as its `StreamWants` asked.
#[derive(Debug)]
pub enum StreamOutput {
    Nothing,
    /// The token `select_next_token` picks, or the error it gives.
    Token(Result<TokenId, RuntimeError>),
    Logits(Vec<f32>),
}

impl StreamWants {
    /// The output for a row whose logits are on the host.
    pub(super) fn output(self, logits: Vec<f32>) -> StreamOutput {
        match self {
            Self::Nothing => StreamOutput::Nothing,
            Self::Token => StreamOutput::Token(select_next_token(&logits)),
            Self::Logits => StreamOutput::Logits(logits),
        }
    }
}

/// One sequence's token in a batched step, and what the step returns for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamToken {
    pub slot: usize,
    pub token: TokenId,
    pub wants: StreamWants,
}

/// The states of several sequences, one buffer pool they share, and the KV
/// store reservation that keeps the weight stores off their bytes.
pub struct Qwen4Streams<A> {
    pub(super) states: Vec<Qwen4State<A>>,
    pub(super) scratch: Scratch<A>,
    reservation: KvCacheId,
}

impl<A: DeviceAllocation> Qwen4Streams<A> {
    /// The number of sequences.
    pub const fn len(&self) -> usize {
        self.states.len()
    }

    pub const fn is_empty(&self) -> bool {
        self.states.is_empty()
    }

    /// The rows sequence `slot` has committed.
    pub fn position(&self, slot: usize) -> Option<u64> {
        self.states.get(slot).map(Qwen4State::position)
    }

    /// The rows each sequence can hold.
    pub fn context_capacity(&self) -> u64 {
        self.states.first().map_or(0, Qwen4State::context_capacity)
    }
}

fn generation(error: GenerationError) -> RuntimeError {
    RuntimeError::Generation(Box::new(error))
}

/// A device pick as `select_next_token` reports the same row.
pub(super) fn picked_token(pick: GreedyPick) -> Result<TokenId, RuntimeError> {
    match pick {
        GreedyPick::Token(index) => Ok(TokenId::new(index)),
        GreedyPick::NonFinite { index, bits } => Err(RuntimeError::NonFiniteLogit {
            vocabulary_index: index,
            bits,
        }),
    }
}

/// The tokens a walk's head picked: the device's greedy picks or
/// `select_next_token` over each row's logits.
pub(super) fn picked_tokens(picked: Picked) -> Result<Vec<TokenId>, RuntimeError> {
    match picked {
        Picked::Picks(picks) => picks
            .into_iter()
            .map(|(pick, _)| picked_token(pick))
            .collect(),
        Picked::Tops(_) | Picked::Each(_) => Err(RuntimeError::ForwardContract),
        Picked::Logits(logits) => logits.iter().map(|row| select_next_token(row)).collect(),
    }
}

/// `tokens` with every row wanting `wants`.
fn all_wanting(tokens: &[(usize, TokenId)], wants: StreamWants) -> Vec<StreamToken> {
    let row = |&(slot, token)| StreamToken { slot, token, wants };
    tokens.iter().map(row).collect()
}

impl<B: ModelBackend> Runtime<B> {
    /// States for `streams` sequences of `rows` rows each. Refuses, naming
    /// how many sequences of that context fit, when the KV store cannot hold
    /// them all.
    pub fn new_qwen4_streams(
        &mut self,
        streams: u64,
        rows: u64,
    ) -> Result<Qwen4Streams<B::Allocation>, RuntimeError> {
        if streams == 0 || rows == 0 {
            return Err(RuntimeError::ForwardContract);
        }
        if streams > 1 && self.host_attention_layers > 0 {
            let layers = self.host_attention_layers;
            return Err(HostAttentionError::SeveralStreams { streams, layers }.into());
        }
        let requested = self
            .qwen4_streams_bytes(streams, rows)
            .map_err(generation)?;
        let available = self.kv_cache_store.available_bytes();
        if requested > available {
            let mut fit = 0;
            while fit < streams
                && self
                    .qwen4_streams_bytes(fit + 1, rows)
                    .is_ok_and(|bytes| bytes <= available)
            {
                fit += 1;
            }
            return Err(generation(GenerationError::StreamCapacity {
                streams,
                rows,
                requested,
                available,
                fit,
            }));
        }
        let reservation = self.reserve_state_bytes(requested).map_err(generation)?;
        let count = usize::try_from(streams).map_err(|_| RuntimeError::ForwardContract)?;
        let mut held = Qwen4Streams {
            states: Vec::with_capacity(count),
            scratch: Scratch::shared_by(streams, rows),
            reservation,
        };
        for _ in 0..count {
            match self.new_qwen4_state(rows) {
                Ok(state) => held.states.push(state),
                Err(error) => {
                    // The primary error is the one reported.
                    let _ = self.release_qwen4_streams(held);
                    return Err(error);
                }
            }
        }
        Ok(held)
    }

    /// Reads `tokens` into sequence `slot` at its next position, in prompt
    /// chunks, without logits; the same as `run_qwen4_prompt_chunk` on a
    /// lone state, bit for bit.
    pub fn read_qwen4_stream_prompt(
        &mut self,
        streams: &mut Qwen4Streams<B::Allocation>,
        slot: usize,
        tokens: &[TokenId],
    ) -> Result<(), RuntimeError> {
        let chunk = usize::try_from(self.prompt_chunk)
            .unwrap_or(usize::MAX)
            .max(1);
        let state = streams
            .states
            .get_mut(slot)
            .ok_or(RuntimeError::ForwardContract)?;
        std::mem::swap(&mut state.scratch, &mut streams.scratch);
        let mut result = Ok(());
        for rows in tokens.chunks(chunk) {
            let at = TokenPosition::new(state.position);
            result = self.run_qwen4_prompt_chunk(rows, at, state);
            if result.is_err() {
                break;
            }
        }
        std::mem::swap(&mut state.scratch, &mut streams.scratch);
        result
    }

    /// Reads the next prompt rows of several sequences in one chunk, without
    /// logits: `reads` pairs a slot, in strictly rising order, with the tokens it
    /// reads at its next positions, together at most one prompt chunk of rows. In
    /// `Precise` arithmetic the same as reading each by itself, bit for bit; in
    /// `Fast` too, while the chunk's row count picks the same kernels as each
    /// read's own would. Positions advance only on success; after an error the
    /// named states must be discarded.
    pub fn read_qwen4_streams_prompts(
        &mut self,
        streams: &mut Qwen4Streams<B::Allocation>,
        reads: &[(usize, &[TokenId])],
    ) -> Result<(), RuntimeError> {
        if let [(slot, tokens)] = reads {
            return self.read_qwen4_stream_prompt(streams, *slot, tokens);
        }
        let total: usize = reads.iter().map(|(_, tokens)| tokens.len()).sum();
        let rising = reads.windows(2).all(|pair| pair[0].0 < pair[1].0);
        let first = reads.first().and_then(|(_, tokens)| tokens.first());
        let (Some(first), true) = (first, rising && total as u64 <= self.prompt_chunk) else {
            return Err(RuntimeError::ForwardContract);
        };
        let stop = Some(self.last_state_operation()? + 1);
        let Qwen4Streams {
            states, scratch, ..
        } = streams;
        let mut wanted = reads.iter().peekable();
        let mut lanes = Vec::with_capacity(reads.len());
        let mut rows = Vec::with_capacity(total);
        let mut advanced = Vec::with_capacity(reads.len());
        for (slot, state) in states.iter_mut().enumerate() {
            let Some((_, tokens)) = wanted.next_if(|(wanted, _)| *wanted == slot) else {
                continue;
            };
            self.check_qwen4_layers(state)?;
            let end = state.position.checked_add(tokens.len() as u64);
            let Some(end) = end.filter(|end| *end <= state.capacity && !tokens.is_empty()) else {
                return Err(RuntimeError::ForwardContract);
            };
            rows.extend(
                (state.position..)
                    .zip(*tokens)
                    .map(|(current, token)| Row::new(*token, current, lanes.len())),
            );
            lanes.push(Lane {
                layers: state.layers.as_mut_slice(),
                capacity: state.capacity,
                split: None,
            });
            advanced.push((&mut state.position, end));
        }
        if wanted.next().is_some() {
            return Err(RuntimeError::ForwardContract);
        }
        let at = TokenPosition::new(rows.first().map_or(0, |row| row.current));
        let execution = ExecutionContext::new(ExecutionTraceId::new(0), *first, at);
        let mut measured = TokenExecution::new(execution);
        let result = self.with_prompt_arithmetic(|runtime| {
            let (rows, measured) = (&mut rows, &mut measured);
            runtime.qwen4_rows_picked(rows, &mut lanes, scratch, measured, stop, Pick::Logits)
        });
        for row in rows {
            row.release_into(scratch);
        }
        result?;
        for (position, end) in advanced {
            *position = end;
        }
        Ok(())
    }

    /// Returns sequence `slot` to position zero, as a fresh state would be,
    /// ready for a new prompt; nothing is reallocated.
    pub fn reset_qwen4_stream(
        &mut self,
        streams: &mut Qwen4Streams<B::Allocation>,
        slot: usize,
    ) -> Result<(), RuntimeError> {
        let state = streams
            .states
            .get_mut(slot)
            .ok_or(RuntimeError::ForwardContract)?;
        self.reset_qwen4_state(state)
    }

    /// One decode step: `tokens` pairs a sequence slot, in strictly rising
    /// order, with the token it reads at its next position. Returns each
    /// sequence's logits in the same order, every one equal to what
    /// `run_qwen4_token` gives on that sequence alone. Positions advance only
    /// on success; after an error the stepped states must be discarded.
    pub fn run_qwen4_streams_step(
        &mut self,
        streams: &mut Qwen4Streams<B::Allocation>,
        tokens: &[(usize, TokenId)],
    ) -> Result<Vec<Vec<f32>>, RuntimeError> {
        self.run_qwen4_streams_rows(streams, &all_wanting(tokens, StreamWants::Logits))?
            .into_iter()
            .map(|output| match output {
                StreamOutput::Logits(logits) => Ok(logits),
                StreamOutput::Nothing | StreamOutput::Token(_) => {
                    Err(RuntimeError::ForwardContract)
                }
            })
            .collect()
    }

    /// `run_qwen4_streams_step` that returns for each row what it wants: nothing, its
    /// logits, equal to a lone decode's, or the token they give. When enough rows want
    /// a token the device picks them and only the logits asked for come back. A token
    /// that cannot be picked is that row's error; the step itself has succeeded.
    pub fn run_qwen4_streams_rows(
        &mut self,
        streams: &mut Qwen4Streams<B::Allocation>,
        tokens: &[StreamToken],
    ) -> Result<Vec<StreamOutput>, RuntimeError> {
        match self.qwen4_streams_walk(streams, tokens, Pick::Each)? {
            Picked::Each(outputs) => Ok(outputs),
            Picked::Logits(logits) if logits.is_empty() => {
                Ok(tokens.iter().map(|_| StreamOutput::Nothing).collect())
            }
            Picked::Logits(logits) => Ok(tokens
                .iter()
                .zip(logits)
                .map(|(row, logits)| row.wants.output(logits))
                .collect()),
            Picked::Picks(_) | Picked::Tops(_) => Err(RuntimeError::ForwardContract),
        }
    }

    /// `run_qwen4_streams_step` that returns each sequence's next token, the
    /// one `select_next_token` picks from its logits, error included.
    pub fn run_qwen4_streams_greedy(
        &mut self,
        streams: &mut Qwen4Streams<B::Allocation>,
        tokens: &[(usize, TokenId)],
    ) -> Result<Vec<TokenId>, RuntimeError> {
        self.run_qwen4_streams_rows(streams, &all_wanting(tokens, StreamWants::Token))?
            .into_iter()
            .map(|output| match output {
                StreamOutput::Token(token) => token,
                StreamOutput::Nothing | StreamOutput::Logits(_) => {
                    Err(RuntimeError::ForwardContract)
                }
            })
            .collect()
    }

    /// Several consecutive tokens of sequence `slot` in one step, at its next
    /// positions; returns the token `select_next_token` picks after each row,
    /// error included. Equal, token for token, to decoding them one at a time.
    pub fn run_qwen4_stream_greedy_rows(
        &mut self,
        streams: &mut Qwen4Streams<B::Allocation>,
        slot: usize,
        tokens: &[TokenId],
    ) -> Result<Vec<TokenId>, RuntimeError> {
        let first = *tokens.first().ok_or(RuntimeError::ForwardContract)?;
        let state = streams
            .states
            .get_mut(slot)
            .ok_or(RuntimeError::ForwardContract)?;
        std::mem::swap(&mut state.scratch, &mut streams.scratch);
        let position = TokenPosition::new(state.position);
        let execution = ExecutionContext::new(ExecutionTraceId::new(0), first, position);
        let mut measured = TokenExecution::new(execution);
        let picked =
            self.qwen4_walk_picked(tokens, position, state, &mut measured, None, Pick::Greedy);
        std::mem::swap(&mut state.scratch, &mut streams.scratch);
        let picks = picked_tokens(picked?)?;
        if picks.len() != tokens.len() {
            return Err(RuntimeError::ForwardContract);
        }
        Ok(picks)
    }

    /// One walk of the plan for `tokens`, validated and stepped as
    /// `run_qwen4_streams_rows`; the result holds one entry per row, or none
    /// when the walk stopped before the head.
    fn qwen4_streams_walk(
        &mut self,
        streams: &mut Qwen4Streams<B::Allocation>,
        tokens: &[StreamToken],
        pick: Pick,
    ) -> Result<Picked, RuntimeError> {
        let rising = tokens.windows(2).all(|pair| pair[0].slot < pair[1].slot);
        let Some(first_token) = tokens.first().filter(|_| rising).map(|first| first.token) else {
            return Err(RuntimeError::ForwardContract);
        };
        let stop = match tokens.iter().any(|row| row.wants != StreamWants::Nothing) {
            true => None,
            false => Some(self.last_state_operation()? + 1),
        };
        let Qwen4Streams {
            states, scratch, ..
        } = streams;
        let mut wanted = tokens.iter().peekable();
        let mut lanes = Vec::with_capacity(tokens.len());
        let mut rows = Vec::with_capacity(tokens.len());
        let mut stepped = Vec::with_capacity(tokens.len());
        for (slot, state) in states.iter_mut().enumerate() {
            let Some(&StreamToken { token, wants, .. }) = wanted.next_if(|row| row.slot == slot)
            else {
                continue;
            };
            self.check_qwen4_layers(state)?;
            if state.position >= state.capacity {
                return Err(RuntimeError::ForwardContract);
            }
            let mut row = Row::new(token, state.position, lanes.len());
            row.wants = wants;
            rows.push(row);
            lanes.push(Lane {
                layers: state.layers.as_mut_slice(),
                capacity: state.capacity,
                split: None,
            });
            stepped.push(&mut state.position);
        }
        if wanted.next().is_some() {
            return Err(RuntimeError::ForwardContract);
        }
        let position = TokenPosition::new(*stepped[0]);
        let execution = ExecutionContext::new(ExecutionTraceId::new(0), first_token, position);
        let mut measured = TokenExecution::new(execution);
        let result =
            self.qwen4_rows_picked(&mut rows, &mut lanes, scratch, &mut measured, stop, pick);
        for row in rows {
            row.release_into(scratch);
        }
        let picked = result?;
        let count = match &picked {
            Picked::Picks(picks) => picks.len(),
            Picked::Tops(tops) => tops.len(),
            Picked::Logits(logits) => logits.len(),
            Picked::Each(outputs) => outputs.len(),
        };
        if count != tokens.len() && !(stop.is_some() && count == 0) {
            return Err(RuntimeError::ForwardContract);
        }
        for position in stepped {
            *position += 1;
        }
        Ok(picked)
    }

    /// Gives back every state, the shared pool and the KV store reservation.
    pub fn release_qwen4_streams(
        &mut self,
        streams: Qwen4Streams<B::Allocation>,
    ) -> Result<(), RuntimeError> {
        let Qwen4Streams {
            states,
            scratch,
            reservation,
        } = streams;
        let mut first = Ok(());
        for state in states {
            let released = self.release_qwen4_state(state);
            if first.is_ok() {
                first = released;
            }
        }
        for mut allocation in scratch.into_allocations() {
            if let Err(error) = self
                .device_memory
                .release_device_allocation(&mut allocation)
                && first.is_ok()
            {
                first = Err(Site::Stream.err(0, error));
            }
        }
        if let Err(source) = self.kv_cache_store.cancel_reservation(reservation)
            && first.is_ok()
        {
            first = Err(generation(GenerationError::KvGeometry { layer: 0, source }));
        }
        first
    }
}

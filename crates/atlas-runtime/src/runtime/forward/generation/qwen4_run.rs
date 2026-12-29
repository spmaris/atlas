use super::qwen4_host_rows::qwen4_host_rows_bytes;
use super::qwen4_sizing::{
    qwen4_context_limit, qwen4_state_bytes_with, qwen4_streams_bytes_over,
    sequence_reuse_bytes_over,
};
use super::*;
use crate::KvCacheGeometry;
use crate::KvCacheRole;
use crate::runtime::qwen4::Held;
use atlas_core::{KvCacheId, StoredDType};

/// What a decode step brings to the host: the greedy pick with its logit, or every logit.
enum Forward {
    Picked((TokenId, f32)),
    Logits(Vec<f32>),
}

impl<B: ModelBackend> Runtime<B> {
    /// Generation of a Qwen4 plan: prompt tokens run one at a time, those
    /// before the last stop after the last state-carrying operation. With
    /// sequence reuse on, the state is kept for the next generation and a
    /// prompt that extends it forwards only its new tokens.
    pub(super) fn run_qwen4_generation(
        &mut self,
        request: &GenerationRequest,
        observer: &mut dyn GenerationObserver,
        started: Instant,
        sizes: (u64, u64, usize),
    ) -> Result<GenerationOutcome, RuntimeError> {
        let (prompt_tokens, count, length) = sizes;
        let rows = match prompt_tokens.checked_add(count) {
            Some(value) => value,
            None => {
                return Err(failure(GenerationError::AccountingOverflow {
                    quantity: "state rows",
                }));
            }
        };
        let limit = qwen4_context_limit(&self.plan);
        if let Some(limit) = limit
            && rows > limit
        {
            return Err(failure(GenerationError::ContextLimit { rows, limit }));
        }
        let capacity = match self.retained.capacity {
            Some(reuse) => reuse.max(rows).min(limit.unwrap_or(u64::MAX)),
            None => rows,
        };
        let draft = self.qwen4_draft_enabled();
        let bytes = match qwen4_state_bytes_with(&self.plan, capacity, self.prompt_chunk, draft)
            .and_then(|state| match draft {
                true => state
                    .checked_add(sequence_reuse_bytes_over(&self.plan, false)?)
                    .ok_or(GenerationError::AccountingOverflow {
                        quantity: "Qwen4 state bytes",
                    }),
                false => Ok(state),
            })
            .and_then(|state| self.without_host_rows(state, capacity))
        {
            Ok(value) => value,
            Err(error) => return Err(failure(error)),
        };
        let mut tokens = Vec::new();
        let mut steps = Vec::new();
        if let Err(source) = tokens.try_reserve_exact(length) {
            return Err(failure(GenerationError::OutputReservation {
                tokens: count,
                source,
            }));
        }
        if let Err(source) = steps.try_reserve_exact(length) {
            return Err(failure(GenerationError::OutputReservation {
                tokens: count,
                source,
            }));
        }
        let (mut held, reused) = self.acquire_sequence(request.prompt(), capacity, bytes)?;
        let looped = self.qwen4_loop(
            request,
            observer,
            &mut held,
            reused,
            &mut tokens,
            &mut steps,
        );
        let mut cleanup = None;
        if self.retained.capacity.is_some() && looped.is_ok() {
            self.retained.held = Some(held);
        } else if let Err(error) = self.release_held(held) {
            cleanup = Some(Box::new(error));
        }
        conclude(Finished {
            looped,
            cleanup,
            additional: 0,
            tokens,
            steps,
            prompt_tokens,
            reused_prompt_tokens: reused,
            kv_cache_bytes: bytes,
            started,
        })
    }

    /// Device bytes `streams` sequences of `rows` rows hold together: each its
    /// own state, and one pool for the rows of a decode step or a prompt chunk.
    pub(crate) fn qwen4_streams_bytes(
        &self,
        streams: u64,
        rows: u64,
    ) -> Result<u64, GenerationError> {
        if let Some(limit) = qwen4_context_limit(&self.plan)
            && rows > limit
        {
            return Err(GenerationError::ContextLimit { rows, limit });
        }
        let draft = self.qwen4_draft_enabled();
        let bytes = qwen4_streams_bytes_over(&self.plan, streams, rows, self.prompt_chunk, draft)?;
        // With rows in host memory there is one stream; more are refused.
        self.without_host_rows(bytes, rows)
    }

    /// The device bytes of a state of `rows` rows whose `bytes` count every
    /// layer's keys and values: less those that are in host memory.
    fn without_host_rows(&self, bytes: u64, rows: u64) -> Result<u64, GenerationError> {
        let host = qwen4_host_rows_bytes(&self.plan, rows, self.host_attention_layers)?;
        bytes
            .checked_sub(host)
            .ok_or(GenerationError::AccountingOverflow {
                quantity: "Qwen4 state bytes",
            })
    }

    /// Holds `bytes` of the KV store as one reservation so the weight stores
    /// cannot take them; the geometry is an f32 row sequence of that size.
    pub(crate) fn reserve_state_bytes(&mut self, bytes: u64) -> Result<KvCacheId, GenerationError> {
        let available = self.kv_cache_store.available_bytes();
        if bytes > available {
            return Err(GenerationError::KvCapacity {
                requested: bytes,
                available,
            });
        }
        let geometry = KvCacheGeometry::new(
            0,
            KvCacheRole::KeyValue,
            bytes.div_ceil(4).max(1),
            1,
            1,
            StoredDType::F32,
        );
        match self.kv_cache_store.reserve(geometry) {
            Ok(id) => Ok(id),
            Err(source) => Err(GenerationError::KvGeometry { layer: 0, source }),
        }
    }

    fn qwen4_loop(
        &mut self,
        request: &GenerationRequest,
        observer: &mut dyn GenerationObserver,
        held: &mut Held<B::Allocation>,
        reused: u64,
        tokens: &mut Vec<TokenId>,
        steps: &mut Vec<GenerationStep>,
    ) -> Result<(GenerationStopReason, u64), (u64, RuntimeError)> {
        self.draft_stats = None;
        self.draft_walks.clear();
        let greedy = matches!(request.selection(), crate::TokenSelection::Greedy);
        if let Some(policy) = request.draft_policy()
            && greedy
            && self.qwen4_draft_enabled()
        {
            let output = (tokens, steps);
            return self.qwen4_draft_loop(request, observer, held, reused, output, policy);
        }
        let (last, earlier) = match request.prompt().split_last() {
            Some(value) => value,
            None => return Err((0, RuntimeError::ForwardContract)),
        };
        let skip = usize::try_from(reused).unwrap_or(usize::MAX);
        let chunk = usize::try_from(self.prompt_chunk).unwrap_or(usize::MAX);
        let prefill_started = Instant::now();
        let mut position = reused;
        for rows in earlier.get(skip..).unwrap_or_default().chunks(chunk.max(1)) {
            let taken = (position..)
                .take(rows.len())
                .position(|at| observer.prompt_token(at) == GenerationControl::Stop)
                .unwrap_or(rows.len());
            if let Some(run) = rows.get(..taken).filter(|run| !run.is_empty()) {
                let at = TokenPosition::new(position);
                match self.run_qwen4_prompt_chunk(run, at, &mut held.state) {
                    Ok(()) => held.ids.extend_from_slice(run),
                    Err(error) => return Err((position, error)),
                }
            }
            if taken < rows.len() {
                return Ok((
                    GenerationStopReason::Observer,
                    nanoseconds(prefill_started.elapsed()),
                ));
            }
            position += rows.len() as u64;
        }
        let first = match u64::try_from(earlier.len()) {
            Ok(value) => value,
            Err(_) => return Err((0, RuntimeError::ForwardContract)),
        };
        if observer.prompt_token(first) == GenerationControl::Stop {
            return Ok((
                GenerationStopReason::Observer,
                nanoseconds(prefill_started.elapsed()),
            ));
        }
        let prompt_nanoseconds = nanoseconds(prefill_started.elapsed());
        let mut input_token = *last;
        let mut sampler = crate::TokenSampler::new(request.selection());
        for position in first..first.saturating_add(request.max_generated_tokens()) {
            let at = TokenPosition::new(position);
            let execution = ExecutionContext::new(request.trace(), input_token, at);
            let mut measured = TokenExecution::new(execution);
            let forward_started = Instant::now();
            let state = &mut held.state;
            // Without a digest a greedy step needs only the pick, not the logits, on the host.
            let forward = if greedy && !request.logits_digests() {
                self.run_qwen4_token_greedy(input_token, at, state, &mut measured)
                    .map(Forward::Picked)
            } else {
                self.run_qwen4_token_measured(input_token, at, state, &mut measured)
                    .map(Forward::Logits)
            };
            let forward = match forward {
                Ok(value) => value,
                Err(error) => return Err((position, error)),
            };
            held.ids.push(input_token);
            if position == first
                && let Some(mark) = held.mark.as_mut()
                && let Err(error) = self.take_qwen4_mark(&mut held.state, mark)
            {
                return Err((position, error));
            }
            let latency_nanoseconds = forward_started.elapsed().as_nanos();
            measured.summary.execution_nanoseconds =
                latency_nanoseconds.saturating_sub(measured.summary.preparation_nanoseconds);
            let (selected_token, selected_logit, logits) = match forward {
                Forward::Picked((token, logit)) => (token, logit, None),
                Forward::Logits(logits) => {
                    let token = match sampler.next_choice().select(&logits) {
                        Ok(value) => value,
                        Err(error) => return Err((position, error)),
                    };
                    let index = usize::try_from(token.value()).ok();
                    match index.and_then(|index| logits.get(index)).copied() {
                        Some(logit) => (token, logit, Some(logits)),
                        None => return Err((position, RuntimeError::ForwardContract)),
                    }
                }
            };
            tokens.push(selected_token);
            // The next step's checkpoint reads depend only on the token, so
            // they run while the host digests and reports this one.
            if request.stop_token() != Some(selected_token)
                && position + 1 < first.saturating_add(request.max_generated_tokens())
            {
                self.prefetch_qwen4_token(&held.state, selected_token);
            }
            steps.push(GenerationStep {
                input_token,
                position: at,
                selected_token,
                selected_logit,
                logits_digest: logits
                    .filter(|_| request.logits_digests())
                    .map(|logits| crate::logits_digest(&logits)),
                summary: measured.finish(),
                latency_nanoseconds,
                kv_committed_rows: held.state.position(),
                kv_capacity_rows: held.state.context_capacity(),
            });
            let control = match steps.last() {
                Some(step) => observer.generated(step),
                None => return Err((position, RuntimeError::ForwardContract)),
            };
            if request.stop_token() == Some(selected_token) {
                return Ok((GenerationStopReason::StopToken, prompt_nanoseconds));
            }
            if control == GenerationControl::Stop {
                return Ok((GenerationStopReason::Observer, prompt_nanoseconds));
            }
            input_token = selected_token;
        }
        Ok((GenerationStopReason::TokenLimit, prompt_nanoseconds))
    }
}

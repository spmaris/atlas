use super::qwen4_sizing::{qwen4_context_limit, qwen4_state_bytes};
use super::*;
use crate::{KvCacheGeometry, KvCacheRole, Qwen4State};
use atlas_core::{KvCacheId, StoredDType};

fn reservation_failure(source: crate::KvCacheStoreError) -> RuntimeError {
    failure(GenerationError::KvGeometry { layer: 0, source })
}

impl<B: ModelBackend> Runtime<B> {
    /// Generation of a Qwen4 plan: every prompt token runs the full pass one
    /// at a time and updates the recurrent state, non-final prompt logits are
    /// discarded. The state bytes are reserved in the KV store for the whole
    /// run and the state is released on every exit.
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
        if let Some(limit) = qwen4_context_limit(&self.plan)
            && rows > limit
        {
            return Err(failure(GenerationError::ContextLimit { rows, limit }));
        }
        let bytes = match qwen4_state_bytes(&self.plan, rows) {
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
        let reservation = match self.reserve_state_bytes(bytes) {
            Ok(value) => value,
            Err(error) => return Err(failure(error)),
        };
        let mut state = match self.new_qwen4_state(rows) {
            Ok(value) => value,
            Err(primary) => {
                let cancelled = self.kv_cache_store.cancel_reservation(reservation);
                return Err(failure(GenerationError::StateCreation {
                    primary: Box::new(primary),
                    cleanup: cancelled
                        .err()
                        .map(|source| Box::new(reservation_failure(source))),
                }));
            }
        };
        let looped = self.qwen4_loop(request, observer, &mut state, &mut tokens, &mut steps);
        let mut failures = Vec::new();
        if let Err(error) = self.release_qwen4_state(state) {
            failures.push(error);
        }
        if let Err(source) = self.kv_cache_store.cancel_reservation(reservation) {
            failures.push(reservation_failure(source));
        }
        let additional = u64::try_from(failures.len().saturating_sub(1)).unwrap_or(u64::MAX);
        let cleanup = failures.into_iter().next().map(Box::new);
        conclude(Finished {
            looped,
            cleanup,
            additional,
            tokens,
            steps,
            prompt_tokens,
            kv_cache_bytes: bytes,
            started,
        })
    }

    /// Holds `bytes` of the KV store as one reservation so the weight stores
    /// cannot take them; the geometry is an f32 row sequence of that size.
    fn reserve_state_bytes(&mut self, bytes: u64) -> Result<KvCacheId, GenerationError> {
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
        state: &mut Qwen4State<B::Allocation>,
        tokens: &mut Vec<TokenId>,
        steps: &mut Vec<GenerationStep>,
    ) -> Result<(GenerationStopReason, u64), (u64, RuntimeError)> {
        let (last, earlier) = match request.prompt().split_last() {
            Some(value) => value,
            None => return Err((0, RuntimeError::ForwardContract)),
        };
        let prefill_started = Instant::now();
        for (position, token) in (0_u64..).zip(earlier) {
            if observer.prompt_token(position) == GenerationControl::Stop {
                return Ok((
                    GenerationStopReason::Observer,
                    nanoseconds(prefill_started.elapsed()),
                ));
            }
            match self.run_qwen4_token(*token, TokenPosition::new(position), state) {
                Ok(_) => {}
                Err(error) => return Err((position, error)),
            }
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
            let logits = match self.run_qwen4_token_measured(input_token, at, state, &mut measured)
            {
                Ok(value) => value,
                Err(error) => return Err((position, error)),
            };
            let latency_nanoseconds = forward_started.elapsed().as_nanos();
            measured.summary.execution_nanoseconds =
                latency_nanoseconds.saturating_sub(measured.summary.preparation_nanoseconds);
            let selected_token = match sampler.next_choice().select(&logits) {
                Ok(value) => value,
                Err(error) => return Err((position, error)),
            };
            let selected_logit = match usize::try_from(selected_token.value())
                .ok()
                .and_then(|index| logits.get(index))
            {
                Some(value) => *value,
                None => return Err((position, RuntimeError::ForwardContract)),
            };
            tokens.push(selected_token);
            steps.push(GenerationStep {
                input_token,
                position: at,
                selected_token,
                selected_logit,
                logits_digest: crate::logits_digest(&logits),
                summary: measured.finish(),
                latency_nanoseconds,
                kv_committed_rows: state.position(),
                kv_capacity_rows: state.context_capacity(),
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

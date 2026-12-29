use super::*;
use crate::{
    GenerationControl, GenerationError, GenerationObserver, GenerationOutcome, GenerationRequest,
    GenerationStep, GenerationStopReason,
};

mod caches;
mod deepseek_reuse;
mod kv_sizing;
#[cfg(test)]
mod prefill_tests;
mod qwen4_draft_run;
mod qwen4_fast_attention_sizing;
mod qwen4_host_rows;
mod qwen4_reuse;
mod qwen4_run;
mod qwen4_sizing;
pub(in crate::runtime::forward) use self::caches::LayerCaches;
use self::deepseek_reuse::Acquired;
pub(crate) use self::deepseek_reuse::HeldCaches;
pub use self::kv_sizing::{generation_kv_bytes, generation_kv_geometries};
pub use self::qwen4_fast_attention_sizing::qwen4_fast_attention_bytes;
pub(crate) use self::qwen4_host_rows::{RowsPlace, check_host_layers, rows_place};
pub use self::qwen4_host_rows::{
    qwen4_attention_layer_count, qwen4_host_attention_layers, qwen4_host_rows_bytes,
};
pub use self::qwen4_sizing::{
    LARGE_PROMPT_CHUNK_ROWS, PROMPT_CHUNK_ROWS, generation_state_bytes, qwen4_draft_bytes,
    qwen4_streams_bytes, qwen4_streams_bytes_with, sequence_reuse_bytes,
};

struct AlwaysContinue;

impl GenerationObserver for AlwaysContinue {
    fn generated(&mut self, _step: &GenerationStep) -> GenerationControl {
        GenerationControl::Continue
    }
}

fn nanoseconds(elapsed: std::time::Duration) -> u64 {
    u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX)
}

fn failure(error: GenerationError) -> RuntimeError {
    RuntimeError::Generation(Box::new(error))
}

fn totals(steps: &[GenerationStep]) -> Result<(u64, u64), GenerationError> {
    let mut checkpoint = 0_u64;
    let mut h2d = 0_u64;
    for step in steps {
        checkpoint = match checkpoint.checked_add(step.summary.checkpoint_bytes) {
            Some(value) => value,
            None => {
                return Err(GenerationError::AccountingOverflow {
                    quantity: "checkpoint bytes",
                });
            }
        };
        h2d = match h2d.checked_add(step.summary.h2d_bytes) {
            Some(value) => value,
            None => {
                return Err(GenerationError::AccountingOverflow {
                    quantity: "host-to-device bytes",
                });
            }
        };
    }
    Ok((checkpoint, h2d))
}

/// What a generation run leaves behind once its state is released.
struct Finished {
    looped: Result<(GenerationStopReason, u64), (u64, RuntimeError)>,
    cleanup: Option<Box<RuntimeError>>,
    additional: u64,
    tokens: Vec<TokenId>,
    steps: Vec<GenerationStep>,
    prompt_tokens: u64,
    reused_prompt_tokens: u64,
    kv_cache_bytes: u64,
    started: Instant,
}

fn conclude(finished: Finished) -> Result<GenerationOutcome, RuntimeError> {
    let Finished {
        looped,
        cleanup,
        additional,
        tokens,
        steps,
        prompt_tokens,
        reused_prompt_tokens,
        kv_cache_bytes,
        started,
    } = finished;
    let completed_steps = match u64::try_from(steps.len()) {
        Ok(value) => value,
        Err(_) => {
            return Err(failure(GenerationError::AccountingOverflow {
                quantity: "completed steps",
            }));
        }
    };
    match (looped, cleanup) {
        (Err((position, primary)), cleanup) => Err(failure(GenerationError::StepFailed {
            completed_steps,
            position,
            primary: Box::new(primary),
            cleanup,
            additional_cleanup_failures: additional,
        })),
        (Ok(_), Some(first)) => Err(failure(GenerationError::CacheEviction {
            completed_steps,
            first,
            additional_failures: additional,
        })),
        (Ok((stop_reason, prompt_nanoseconds)), None) => {
            let (checkpoint_bytes, h2d_bytes) = match totals(&steps) {
                Ok(value) => value,
                Err(error) => return Err(failure(error)),
            };
            Ok(GenerationOutcome {
                tokens,
                steps,
                stop_reason,
                prompt_tokens,
                reused_prompt_tokens,
                prompt_nanoseconds,
                checkpoint_bytes,
                h2d_bytes,
                kv_cache_bytes,
                total_nanoseconds: started.elapsed().as_nanos(),
            })
        }
    }
}

impl<B> Runtime<B>
where
    B: ModelBackend,
{
    /// Generates up to `request.max_generated_tokens()` tokens, one forward
    /// per token, feeding each selection back as the next input.
    ///
    /// Every prompt token but the last walks the plan only up to its last
    /// attention operation and produces no logits. The run needs
    /// `prompt + max_generated_tokens - 1` KV rows per cache.
    ///
    /// All caches are evicted before returning, on success and on failure.
    /// Cached attention commits per layer, not per token, so a token that fails
    /// at a later layer leaves earlier layers with a committed row; evicting
    /// the whole set removes that state.
    pub fn generate(
        &mut self,
        request: GenerationRequest,
    ) -> Result<GenerationOutcome, RuntimeError> {
        self.generate_observed(request, &mut AlwaysContinue)
    }

    /// [`Runtime::generate`] that hands each generated token to `observer`
    /// right after its step is recorded, never for a prompt token. The
    /// observer's `Stop` ends the run with `GenerationStopReason::Observer`;
    /// the caches are evicted on that exit too.
    pub fn generate_observed(
        &mut self,
        request: GenerationRequest,
        observer: &mut dyn GenerationObserver,
    ) -> Result<GenerationOutcome, RuntimeError> {
        let started = Instant::now();
        let result = self.run_generation(&request, observer, started);
        match &result {
            Ok(outcome) => tracing::info!(
                execution_trace_id = request.trace().value(),
                start_position = request.start_position().value(),
                prompt_tokens = outcome.prompt_tokens,
                requested_tokens = request.max_generated_tokens(),
                generated_tokens = outcome.tokens.len(),
                checkpoint_bytes = outcome.checkpoint_bytes,
                h2d_bytes = outcome.h2d_bytes,
                kv_cache_bytes = outcome.kv_cache_bytes,
                total_nanoseconds = outcome.total_nanoseconds,
                "generation summary"
            ),
            Err(error) => tracing::error!(
                execution_trace_id = request.trace().value(),
                start_position = request.start_position().value(),
                requested_tokens = request.max_generated_tokens(),
                total_nanoseconds = started.elapsed().as_nanos(),
                error = %error,
                "generation failed"
            ),
        }
        result
    }

    fn run_generation(
        &mut self,
        request: &GenerationRequest,
        observer: &mut dyn GenerationObserver,
        started: Instant,
    ) -> Result<GenerationOutcome, RuntimeError> {
        let excluded = self.plan.excluded_tokens();
        if let Some(token) = request.prompt().iter().find(|id| excluded.contains(id)) {
            return Err(failure(GenerationError::ExcludedToken {
                token: token.value(),
            }));
        }
        let count = request.max_generated_tokens();
        let start = request.start_position().value();
        if count == 0 {
            return Err(failure(GenerationError::ZeroTokens));
        }
        let prompt_tokens = match u64::try_from(request.prompt().len()) {
            Ok(0) => return Err(failure(GenerationError::EmptyPrompt)),
            Ok(value) => value,
            Err(_) => {
                return Err(failure(GenerationError::AccountingOverflow {
                    quantity: "prompt tokens",
                }));
            }
        };
        if start.checked_add(count).is_none() {
            return Err(failure(GenerationError::PositionOverflow {
                start_position: start,
                tokens: count,
            }));
        }
        if start != 0 {
            return Err(failure(GenerationError::NonZeroStartPosition {
                start_position: start,
            }));
        }
        let length = match usize::try_from(count) {
            Ok(value) => value,
            Err(_) => {
                return Err(failure(GenerationError::CountNotAddressable {
                    tokens: count,
                }));
            }
        };
        // Every forward but the last selection's feeds a row: the prompt, then
        // all generated tokens but the last. Added to the count rather than to
        // the total so a huge count still reaches the capacity refusal.
        let rows = match prompt_tokens
            .checked_sub(1)
            .and_then(|earlier| count.checked_add(earlier))
        {
            Some(value) => value,
            None => {
                return Err(failure(GenerationError::AccountingOverflow {
                    quantity: "KV rows",
                }));
            }
        };
        // A host load that failed earlier gets one new attempt with this request.
        match self.recover_failed_host_loads() {
            Ok(_) => {}
            Err(error) => return Err(error),
        }
        if plan_is_qwen4_kind(&self.plan) {
            return self.run_qwen4_generation(
                request,
                observer,
                started,
                (prompt_tokens, count, length),
            );
        }
        let acquired = self.acquire_caches(request.prompt(), rows)?;
        let (mut tokens, mut steps) = (Vec::new(), Vec::new());
        let reserved = tokens
            .try_reserve_exact(length)
            .and_then(|()| steps.try_reserve_exact(length));
        if let Err(source) = reserved {
            let _ = self.keep_or_evict_caches(acquired, std::iter::empty(), false);
            return Err(failure(GenerationError::OutputReservation {
                tokens: count,
                source,
            }));
        }
        let (reused, bytes) = (acquired.reused, acquired.bytes);
        let held = usize::try_from(reused).ok();
        let held = held.and_then(|held| request.prompt().get(..held));
        let looped = match self.restart_engram_history(held.unwrap_or_default()) {
            Ok(()) => self.generation_loop(request, observer, &acquired, &mut tokens, &mut steps),
            Err(error) => Err((reused, error)),
        };
        // A stopped prompt leaves rows nobody reads any more.
        let looped = match (looped, self.release_engram_rows()) {
            (Ok(_), Err(error)) => Err((reused, error)),
            (looped, _) => looped,
        };
        let forwarded = request.prompt().iter().chain(&tokens).copied();
        let (cleanup, additional) = self.keep_or_evict_caches(acquired, forwarded, looped.is_ok());
        conclude(Finished {
            looped,
            cleanup,
            additional,
            tokens,
            steps,
            prompt_tokens,
            reused_prompt_tokens: reused,
            kv_cache_bytes: bytes,
            started,
        })
    }

    /// Prefills the prompt past the `reused` tokens the caches already hold,
    /// then runs every generation step. An error carries
    /// the failing position. The output vectors were reserved to the full
    /// count, so pushes never reallocate. Returns why the run ended and the
    /// nanoseconds of the logits-free prefill forwards. The observer is
    /// polled before each prompt token's forward and between the layers of a
    /// chunk of them; a stop there ends the run as
    /// [`GenerationStopReason::Observer`] with no generated step, and the
    /// nanoseconds cover only the prefill done so far. After a stop between
    /// layers every cache is cut back to the rows all layers hold.
    fn generation_loop(
        &mut self,
        request: &GenerationRequest,
        observer: &mut dyn GenerationObserver,
        acquired: &Acquired,
        tokens: &mut Vec<TokenId>,
        steps: &mut Vec<GenerationStep>,
    ) -> Result<(GenerationStopReason, u64), (u64, RuntimeError)> {
        let (last, earlier) = match request.prompt().split_last() {
            Some(value) => value,
            None => return Err((0, RuntimeError::ForwardContract)),
        };
        let (caches, reused) = (acquired.caches.as_slice(), acquired.reused);
        let prefill_started = Instant::now();
        let skip = usize::try_from(reused).unwrap_or(usize::MAX);
        let pending = earlier.get(skip..).unwrap_or_default();
        let positions: Vec<(u64, TokenId)> = (reused..).zip(pending.iter().copied()).collect();
        for group in positions.chunks(self.prompt_lanes) {
            let polled = group
                .iter()
                .take_while(|&&(position, _)| {
                    observer.prompt_token(position) != GenerationControl::Stop
                })
                .count();
            // A prompt token selects nothing: its forward stops after the last
            // attention operation, so no logits exist to release.
            let mut ready = group.get(..polled).unwrap_or_default();
            while !ready.is_empty() {
                let done = self.prefill_lanes(request, caches, ready, observer)?;
                if done.stopped {
                    let first = ready.first().map_or(reused, |&(position, _)| position);
                    let kept = first.saturating_add(done.walked as u64);
                    self.truncate_caches(caches, &acquired.ratios, kept)
                        .map_err(|error| (kept, error))?;
                    return Ok((
                        GenerationStopReason::Observer,
                        nanoseconds(prefill_started.elapsed()),
                    ));
                }
                ready = ready.get(done.walked.max(1)..).unwrap_or_default();
            }
            if polled < group.len() {
                return Ok((
                    GenerationStopReason::Observer,
                    nanoseconds(prefill_started.elapsed()),
                ));
            }
        }
        let first = match u64::try_from(earlier.len()) {
            Ok(value) => value,
            Err(_) => return Err((0, RuntimeError::ForwardContract)),
        };
        // The last prompt token is the first generation step's input, so it
        // is polled here, before its forward, like every earlier prompt token.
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
            let (outcome, latency_nanoseconds) = match self.forward_position(
                request,
                caches,
                input_token,
                position,
                sampler.next_choice(),
            ) {
                Ok(value) => value,
                Err(error) => return Err((position, error)),
            };
            // The logits stay resident after a forward; release them so one
            // token's activation capacity serves any count.
            match self.evict_activation(outcome.logits()) {
                Ok(_) => {}
                Err(error) => return Err((position, error)),
            }
            let (kv_committed_rows, kv_capacity_rows) = match self.generation_kv_rows(caches) {
                Ok(value) => value,
                Err(error) => return Err((position, error)),
            };
            let selected_token = outcome.selected_token();
            let selected_logit = outcome.selected_logit();
            let logits_digest = outcome.logits_digest();
            tokens.push(selected_token);
            steps.push(GenerationStep {
                input_token,
                position: at,
                selected_token,
                selected_logit,
                logits_digest,
                summary: outcome.into_summary(),
                latency_nanoseconds,
                kv_committed_rows,
                kv_capacity_rows,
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

    fn forward_position(
        &mut self,
        request: &GenerationRequest,
        caches: &[LayerCaches],
        token: TokenId,
        position: u64,
        choice: crate::TokenChoice,
    ) -> Result<(ForwardOutcome, u128), RuntimeError> {
        let execution = ExecutionContext::new(request.trace(), token, TokenPosition::new(position));
        let started = Instant::now();
        let digest = request.logits_digests();
        let forward = self.execute_forward(execution, Some(caches), choice, digest);
        let latency_nanoseconds = started.elapsed().as_nanos();
        match forward {
            Ok(outcome) => Ok((outcome, latency_nanoseconds)),
            Err(error) => Err(error),
        }
    }
}

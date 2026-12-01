use super::*;
use crate::{GenerationError, GenerationOutcome, GenerationRequest, GenerationStep};

mod caches;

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

impl<B> Runtime<B>
where
    B: EmbeddingExecutionBackend
        + LinearExecutionBackend
        + RmsNormalizationExecutionBackend
        + RotaryExecutionBackend
        + SingleTokenAttentionExecutionBackend
        + atlas_backend::PrefixAttentionExecutionBackend
        + ResidualExecutionBackend
        + RouterScoreReadbackBackend
        + SiluExecutionBackend
        + MultiplyExecutionBackend
        + ScaleExecutionBackend
        + PackedF4ExecutionBackend
        + HyperConnectionExecutionBackend
        + BlockScaledFp8LinearBackend
        + UnweightedRmsNormalizationExecutionBackend
        + TailRotaryExecutionBackend
        + SinkAttentionExecutionBackend
        + ActivationQuantizationExecutionBackend
        + KvFakeQuantizationExecutionBackend
        + Bf16RoundingExecutionBackend
        + BoundedF32ReadbackBackend,
{
    pub fn generate(
        &mut self,
        request: GenerationRequest,
    ) -> Result<GenerationOutcome, RuntimeError> {
        let started = Instant::now();
        let result = self.run_generation(request, started);
        match &result {
            Ok(outcome) => tracing::info!(
                execution_trace_id = request.trace().value(),
                start_position = request.start_position().value(),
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
        request: GenerationRequest,
        started: Instant,
    ) -> Result<GenerationOutcome, RuntimeError> {
        let count = request.max_generated_tokens();
        let start = request.start_position().value();
        if count == 0 {
            return Err(failure(GenerationError::ZeroTokens));
        }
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
        let plan = match self.plan_generation_caches(count) {
            Ok(value) => value,
            Err(error) => return Err(failure(error)),
        };
        let mut tokens = Vec::new();
        match tokens.try_reserve_exact(length) {
            Ok(()) => {}
            Err(source) => {
                return Err(failure(GenerationError::OutputReservation {
                    tokens: count,
                    source,
                }));
            }
        }
        let mut steps = Vec::new();
        match steps.try_reserve_exact(length) {
            Ok(()) => {}
            Err(source) => {
                return Err(failure(GenerationError::OutputReservation {
                    tokens: count,
                    source,
                }));
            }
        }
        let caches = match self.create_generation_caches(&plan.geometries) {
            Ok(value) => value,
            Err(error) => return Err(failure(error)),
        };
        let looped = self.generation_loop(request, &caches, &mut tokens, &mut steps);
        let (cleanup, additional) = self.evict_generation_caches(&caches);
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
            (Ok(()), Some(first)) => Err(failure(GenerationError::CacheEviction {
                completed_steps,
                first,
                additional_failures: additional,
            })),
            (Ok(()), None) => {
                let (checkpoint_bytes, h2d_bytes) = match totals(&steps) {
                    Ok(value) => value,
                    Err(error) => return Err(failure(error)),
                };
                Ok(GenerationOutcome {
                    tokens,
                    steps,
                    checkpoint_bytes,
                    h2d_bytes,
                    kv_cache_bytes: plan.bytes,
                    total_nanoseconds: started.elapsed().as_nanos(),
                })
            }
        }
    }

    fn generation_loop(
        &mut self,
        request: GenerationRequest,
        caches: &[(u32, KvCacheId)],
        tokens: &mut Vec<TokenId>,
        steps: &mut Vec<GenerationStep>,
    ) -> Result<(), (u64, RuntimeError)> {
        let mut input_token = request.initial_token();
        for position in 0..request.max_generated_tokens() {
            let at = TokenPosition::new(position);
            let execution = ExecutionContext::new(request.trace(), input_token, at);
            let step_started = Instant::now();
            let forward = self.execute_forward(execution, Some(caches));
            let latency_nanoseconds = step_started.elapsed().as_nanos();
            let outcome = match forward {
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
            input_token = selected_token;
        }
        Ok(())
    }
}

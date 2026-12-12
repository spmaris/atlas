use super::*;
use crate::runtime::weight_eviction::Tier;

#[derive(Clone, Debug, PartialEq)]
pub struct ForwardOutcome {
    logits: ActivationId,
    selected_token: TokenId,
    summary: TokenSummary,
    selected_logit: f32,
    logits_digest: u64,
}

impl ForwardOutcome {
    #[must_use]
    pub const fn logits(&self) -> ActivationId {
        self.logits
    }

    #[must_use]
    pub const fn selected_token(&self) -> TokenId {
        self.selected_token
    }

    #[must_use]
    pub const fn selected_logit(&self) -> f32 {
        self.selected_logit
    }

    #[must_use]
    pub const fn logits_digest(&self) -> u64 {
        self.logits_digest
    }

    #[must_use]
    pub const fn summary(&self) -> &TokenSummary {
        &self.summary
    }

    #[must_use]
    pub fn into_summary(self) -> TokenSummary {
        self.summary
    }
}

enum TokenForward {
    Selected(ForwardOutcome),
    Prefilled(TokenSummary),
}

/// Selects the next token deterministically from host `F32` logits.
///
/// Every element is checked for finiteness before a selection is published so
/// a trailing `NaN` or infinity is never silently ignored. Ties are broken in
/// favor of the lower vocabulary index (`TokenId`).
pub fn select_next_token(logits: &[f32]) -> Result<TokenId, RuntimeError> {
    const CHUNK: usize = 64;
    let Some(&first) = logits.first() else {
        return Err(RuntimeError::EmptyLogitsSelection);
    };
    let (mut best_index, mut best_value) = (0_usize, first);
    // Branch-free chunk maxima keep the scan vectorized; a chunk wins only with a strictly larger value, at the
    // first index holding it, which is the serial first-maximum rule.
    for (chunk_index, chunk) in logits.chunks(CHUNK).enumerate() {
        if !chunk.iter().fold(true, |ok, v| ok & v.is_finite()) {
            let index = chunk_index * CHUNK + chunk.iter().take_while(|v| v.is_finite()).count();
            return Err(RuntimeError::NonFiniteLogit {
                vocabulary_index: index,
                bits: logits[index].to_bits(),
            });
        }
        let mut lanes = [f32::NEG_INFINITY; 8];
        let (groups, remainder) = chunk.as_chunks::<8>();
        for &value in remainder {
            lanes[0] = if value > lanes[0] { value } else { lanes[0] };
        }
        for group in groups {
            for (lane, &value) in lanes.iter_mut().zip(group) {
                *lane = if value > *lane { value } else { *lane };
            }
        }
        let top = lanes
            .into_iter()
            .fold(f32::NEG_INFINITY, |a, b| if b > a { b } else { a });
        if top > best_value {
            best_value = top;
            best_index = chunk_index * CHUNK + chunk.iter().take_while(|&&v| v != top).count();
        }
    }
    let token = match u64::try_from(best_index) {
        Ok(value) => value,
        Err(_) => return Err(RuntimeError::ForwardContract),
    };
    Ok(TokenId::new(token))
}

impl<B> Runtime<B>
where
    B: ModelBackend,
{
    pub fn execute_single_token_forward(
        &mut self,
        execution: ExecutionContext,
    ) -> Result<ForwardOutcome, RuntimeError> {
        self.execute_forward(execution, None, crate::TokenChoice::Greedy)
    }

    pub(super) fn execute_forward(
        &mut self,
        execution: ExecutionContext,
        caches: Option<&[LayerCaches]>,
        choice: crate::TokenChoice,
    ) -> Result<ForwardOutcome, RuntimeError> {
        match self.forward_token(execution, caches, choice, false) {
            Ok(TokenForward::Selected(outcome)) => Ok(outcome),
            Ok(TokenForward::Prefilled(_)) => Err(RuntimeError::ForwardContract),
            Err(error) => Err(error),
        }
    }

    /// The forward of a non-final prompt token over the run's caches: it walks
    /// the plan only up to and including the last attention operation, the only
    /// operations later positions read, and skips the rest of the last layer,
    /// the stream collapse, final normalization, LM head, logits readback and
    /// selection. A plan without an attention operation runs the full forward
    /// and releases its logits.
    pub(super) fn execute_prefill_forward(
        &mut self,
        execution: ExecutionContext,
        caches: &[LayerCaches],
    ) -> Result<TokenSummary, RuntimeError> {
        match self.forward_token(execution, Some(caches), crate::TokenChoice::Greedy, true) {
            Ok(TokenForward::Prefilled(summary)) => Ok(summary),
            Ok(TokenForward::Selected(outcome)) => match self.evict_activation(outcome.logits()) {
                Ok(_) => Ok(outcome.into_summary()),
                Err(error) => Err(error),
            },
            Err(error) => Err(error),
        }
    }

    fn forward_token(
        &mut self,
        execution: ExecutionContext,
        caches: Option<&[LayerCaches]>,
        choice: crate::TokenChoice,
        prefill: bool,
    ) -> Result<TokenForward, RuntimeError> {
        let mut token = TokenExecution::new(execution);
        token.choice = choice;
        let before_activation_quarantine = self.activation_store.quarantined_bytes();
        let before_weight_quarantine = self.weights.device_store.quarantined_bytes();
        // Four fixed ownership slots. Single-stream plans use three: current,
        // next and the residual output. Hyper-connection plans use all four:
        // streams, coefficients, mixed row / sublayer output, and the next
        // streams or sublayer output, because streams, coefficients, sublayer
        // output and new streams are all live while StreamCombine retires.
        // Every live activation enters exactly one slot before retirement can
        // fail, so the outer failure drain remains the sole cleanup owner.
        let mut slots = [None; 4];
        self.open_token_deferral();
        // Bytes a failed barrier of an earlier token left retiring are
        // released before the walk starts, while nothing is in flight.
        let result = match self.flush_before_staging(0) {
            Ok(()) => self.run_forward_plan(execution, &mut token, &mut slots, caches, prefill),
            Err(error) => Err(error),
        };
        let result = self.settle_token_window(result, &mut slots, &mut token);
        match result {
            Ok(None) => Ok(TokenForward::Prefilled(token.finish())),
            Ok(Some((logits, selected_token))) => {
                let (selected_logit, logits_digest) = match token.logits {
                    Some(value) => value,
                    None => {
                        // Selection always records the logits; release the
                        // resident ones before refusing.
                        return match self.evict_activation(logits) {
                            Ok(_) => Err(RuntimeError::ForwardContract),
                            Err(error) => Err(error),
                        };
                    }
                };
                let summary = token.finish();
                Ok(TokenForward::Selected(ForwardOutcome {
                    logits,
                    selected_token,
                    summary,
                    selected_logit,
                    logits_digest,
                }))
            }
            Err(primary) => {
                token.summary.failed = true;
                let error = match self.drain_forward_slots(&mut slots, Some(primary), &mut token) {
                    Some(combined) => combined,
                    None => RuntimeError::ForwardContract,
                };
                let current_activation_quarantine = self
                    .activation_store
                    .quarantined_bytes()
                    .saturating_sub(before_activation_quarantine);
                let current_weight_quarantine = self
                    .weights
                    .device_store
                    .quarantined_bytes()
                    .saturating_sub(before_weight_quarantine);
                let total_quarantined =
                    current_activation_quarantine.saturating_add(current_weight_quarantine);
                if total_quarantined > token.summary.quarantined_bytes {
                    let delta = total_quarantined - token.summary.quarantined_bytes;
                    token.quarantine(delta);
                }
                let _summary = token.finish();
                Err(error)
            }
        }
    }

    pub(super) fn retire_forward_slot(
        &mut self,
        slots: &mut [Option<ActivationId>; 4],
        index: usize,
        token: &mut TokenExecution,
    ) -> Result<(), RuntimeError> {
        match slots[index].take() {
            Some(id) => match self.evict_activation(id) {
                Ok(_) => {
                    token.cleanup(CleanupStatus::Released);
                    Ok(())
                }
                Err(error) => {
                    token.cleanup(CleanupStatus::Failed);
                    Err(error)
                }
            },
            None => Ok(()),
        }
    }

    pub(super) fn prepare_action_measured(
        &mut self,
        action: SchedulerAction,
        token: &mut TokenExecution,
    ) -> Result<(), RuntimeError> {
        let mut measurements = PreparationMeasurements::default();
        let before_quarantine = self.weights.device_store.quarantined_bytes();
        let result = match action {
            SchedulerAction::EnsureHost {
                group,
                operation_index,
                execution,
            } => {
                let started = Instant::now();
                let outcome = self.ensure_weight_group(
                    Tier::Host,
                    group,
                    operation_index,
                    execution,
                    &mut measurements,
                );
                crate::observability::add_time(
                    &mut measurements.preparation_nanoseconds,
                    started.elapsed().as_nanos(),
                    &mut measurements.measurement_saturated,
                );
                outcome.map(|_| ())
            }
            SchedulerAction::EnsureDevice {
                group,
                operation_index,
                execution,
            } => {
                let started = Instant::now();
                let before_sync = measurements.synchronization_nanoseconds;
                let outcome = self.ensure_weight_group(
                    Tier::Device,
                    group,
                    operation_index,
                    execution,
                    &mut measurements,
                );
                crate::observability::add_time(
                    &mut measurements.preparation_nanoseconds,
                    started
                        .elapsed()
                        .as_nanos()
                        .saturating_sub(measurements.synchronization_nanoseconds - before_sync),
                    &mut measurements.measurement_saturated,
                );
                outcome.map(|_| ())
            }
            _ => Err(RuntimeError::ForwardContract),
        };
        token.record_preparation(measurements);
        let quarantined = self
            .weights
            .device_store
            .quarantined_bytes()
            .saturating_sub(before_quarantine);
        token.quarantine(quarantined);
        result
    }

    pub(super) fn run_attention_operation(
        &mut self,
        index: usize,
        current: ActivationId,
        execution: ExecutionContext,
        token: &mut TokenExecution,
        caches: Option<&[LayerCaches]>,
    ) -> Result<ActivationId, RuntimeError> {
        let layer_caches = match (caches, self.plan.operations().get(index).map(|o| o.kind())) {
            (Some(caches), Some(&OperationKind::Attention { layer })) => {
                caches.iter().find(|cached| cached.layer == layer).copied()
            }
            _ => None,
        };
        let input = match layer_caches {
            Some(layer) => layer.attention_input(execution, current),
            None => OperationInput::Activation {
                execution,
                activation: current,
            },
        };
        let actions = match self.next_actions(index, Some(input), None) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let mut output = None;
        for action in actions {
            match action {
                SchedulerAction::EnsureHost { .. } | SchedulerAction::EnsureDevice { .. } => {
                    match self.prepare_action_measured(action, token) {
                        Ok(()) => {}
                        Err(error) => return Err(error),
                    }
                }
                SchedulerAction::Execute { .. } => {
                    let mut measurements = self.numerical_measurements(index);
                    let res =
                        self.execute_attention_scheduler_action_measured(action, &mut measurements);
                    token.record_execution(measurements);
                    match res {
                        Ok(SchedulerActionOutcome::Executed { activation, .. }) => {
                            output = Some(activation);
                        }
                        Ok(_) => return Err(RuntimeError::ForwardContract),
                        Err(error) => return Err(error),
                    }
                }
                _ => return Err(RuntimeError::ForwardContract),
            }
        }
        match output {
            Some(value) => Ok(value),
            None => Err(RuntimeError::ForwardContract),
        }
    }

    pub(super) fn run_stream_operation(
        &mut self,
        index: usize,
        input: OperationInput,
        token: &mut TokenExecution,
    ) -> Result<SchedulerActionOutcome, RuntimeError> {
        let actions = match self.next_actions(index, Some(input), None) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let mut outcome = None;
        for action in actions {
            match action {
                SchedulerAction::EnsureHost { .. } | SchedulerAction::EnsureDevice { .. } => {
                    match self.prepare_action_measured(action, token) {
                        Ok(()) => {}
                        Err(error) => return Err(error),
                    }
                }
                SchedulerAction::Execute {
                    operation_index,
                    input,
                } => {
                    let res = self.execute_stream_measured(
                        operation_index,
                        input,
                        &mut token.summary.execution_nanoseconds,
                        &mut token.summary.synchronization_nanoseconds,
                        &mut token.summary.measurement_saturated,
                    );
                    match res {
                        Ok(value) => outcome = Some(value),
                        Err(error) => return Err(error),
                    }
                }
                _ => return Err(RuntimeError::ForwardContract),
            }
        }
        match outcome {
            Some(value) => Ok(value),
            None => Err(RuntimeError::ForwardContract),
        }
    }

    pub(super) fn read_and_select_logits(
        &mut self,
        operation: usize,
        logits_id: ActivationId,
        vocabulary: u64,
        token: &mut TokenExecution,
    ) -> Result<TokenId, RuntimeError> {
        let count = match usize::try_from(vocabulary) {
            Ok(value) if value != 0 => value,
            _ => return Err(RuntimeError::ForwardContract),
        };
        let mut host_logits = Vec::new();
        match host_logits.try_reserve_exact(count) {
            Ok(()) => {}
            Err(source) => return Err(RuntimeError::LogitsHostAllocation { source }),
        }
        host_logits.resize(count, 0.0_f32);
        let device = self.device_memory.device().id();
        let (view, _, bytes) = match activation_view_1d(
            &self.activation_store,
            logits_id,
            Some(vocabulary),
            device,
            || RuntimeError::ForwardContract,
            |source| RuntimeError::LogitsReadback { operation, source },
        ) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        crate::observability::add(
            &mut token.summary.logits_readback_bytes_attempted,
            bytes,
            &mut token.summary.measurement_saturated,
        );
        let started = Instant::now();
        let copy = self.device_memory.read_f32_slice(view, &mut host_logits);
        crate::observability::add_time(
            &mut token.summary.logits_readback_nanoseconds,
            started.elapsed().as_nanos(),
            &mut token.summary.measurement_saturated,
        );
        match copy {
            Ok(()) => {}
            Err(source) => return Err(RuntimeError::LogitsReadback { operation, source }),
        }
        let started = Instant::now();
        let sync = self.device_memory.wait();
        crate::observability::add_time(
            &mut token.summary.synchronization_nanoseconds,
            started.elapsed().as_nanos(),
            &mut token.summary.measurement_saturated,
        );
        match sync {
            Ok(()) => {
                crate::observability::add(
                    &mut token.summary.logits_readback_bytes,
                    bytes,
                    &mut token.summary.measurement_saturated,
                );
                // The readback wait doubles as the barrier of a token window.
                match self.release_after_wait() {
                    Ok(()) => {}
                    Err(error) => return Err(error),
                }
            }
            Err(source) => {
                crate::observability::add(
                    &mut token.summary.logits_readback_bytes_uncertain,
                    bytes,
                    &mut token.summary.measurement_saturated,
                );
                return Err(RuntimeError::LogitsReadback { operation, source });
            }
        }
        let selected = match token.choice.select(&host_logits) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let selected_logit = usize::try_from(selected.value())
            .ok()
            .and_then(|index| host_logits.get(index).copied());
        match selected_logit {
            Some(logit) => {
                token.logits = Some((logit, crate::generation::logits_digest(&host_logits)));
                Ok(selected)
            }
            None => Err(RuntimeError::ForwardContract),
        }
    }
}

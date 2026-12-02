use super::*;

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

/// Selects the next token deterministically from host `F32` logits.
///
/// Every element is checked for finiteness before a selection is published so
/// a trailing `NaN` or infinity is never silently ignored. Ties are broken in
/// favor of the lower vocabulary index (`TokenId`).
pub fn select_next_token(logits: &[f32]) -> Result<TokenId, RuntimeError> {
    if logits.is_empty() {
        return Err(RuntimeError::EmptyLogitsSelection);
    }
    let mut best_index = 0_usize;
    let mut best_value = f32::NEG_INFINITY;
    for (index, &value) in logits.iter().enumerate() {
        if !value.is_finite() {
            return Err(RuntimeError::NonFiniteLogit {
                vocabulary_index: index,
                bits: value.to_bits(),
            });
        }
        if index == 0 || value > best_value {
            best_index = index;
            best_value = value;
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
        + LinearExecutionBackend
        + CompressorPoolExecutionBackend
        + DeviceCopyExecutionBackend
        + BoundedF32ReadbackBackend,
{
    pub fn execute_single_token_forward(
        &mut self,
        execution: ExecutionContext,
    ) -> Result<ForwardOutcome, RuntimeError> {
        self.execute_forward(execution, None)
    }

    pub(super) fn execute_forward(
        &mut self,
        execution: ExecutionContext,
        caches: Option<&[LayerCaches]>,
    ) -> Result<ForwardOutcome, RuntimeError> {
        let mut token = TokenExecution::new(execution);
        let before_activation_quarantine = self.activation_store.quarantined_bytes();
        let before_weight_quarantine = self.device_store.quarantined_bytes();
        // Four fixed ownership slots. Single-stream plans use three: current,
        // next and the residual output. Hyper-connection plans use all four:
        // streams, coefficients, mixed row / sublayer output, and the next
        // streams or sublayer output, because streams, coefficients, sublayer
        // output and new streams are all live while StreamCombine retires.
        // Every live activation enters exactly one slot before retirement can
        // fail, so the outer failure drain remains the sole cleanup owner.
        let mut slots = [None; 4];
        let result = self.run_forward_plan(execution, &mut token, &mut slots, caches);
        match result {
            Ok((logits, selected_token)) => {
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
                Ok(ForwardOutcome {
                    logits,
                    selected_token,
                    summary,
                    selected_logit,
                    logits_digest,
                })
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

    fn drain_forward_slots(
        &mut self,
        slots: &mut [Option<ActivationId>; 4],
        mut primary: Option<RuntimeError>,
        token: &mut TokenExecution,
    ) -> Option<RuntimeError> {
        for slot in slots {
            if let Some(id) = slot.take() {
                match self.evict_activation(id) {
                    Ok(_) => token.cleanup(CleanupStatus::Released),
                    Err(secondary) => {
                        token.cleanup(CleanupStatus::Failed);
                        primary = Some(match primary {
                            Some(first) => RuntimeError::ForwardCleanup {
                                primary: Box::new(first),
                                secondary: Box::new(secondary),
                            },
                            None => secondary,
                        });
                    }
                }
            }
        }
        primary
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
        let before_quarantine = self.device_store.quarantined_bytes();
        let result = match action {
            SchedulerAction::EnsureHost {
                group,
                operation_index,
                execution,
            } => {
                let started = Instant::now();
                let outcome = self.ensure_host_group_measured(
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
                let outcome = self.ensure_device_group_measured(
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
            Some(LayerCaches {
                primary,
                pooling: Some((pre_pool, compressed)),
                ..
            }) => OperationInput::ActivationWithKvCaches {
                execution,
                activation: current,
                window: primary,
                pre_pool,
                compressed,
            },
            Some(LayerCaches {
                primary,
                pooling: None,
                ..
            }) => OperationInput::ActivationWithKvCache {
                execution,
                activation: current,
                kv_cache: primary,
            },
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
                    let mut measurements = crate::observability::ExecutionMeasurements::default();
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
        let sync = self.device_memory.synchronize_f32_readback();
        crate::observability::add_time(
            &mut token.summary.synchronization_nanoseconds,
            started.elapsed().as_nanos(),
            &mut token.summary.measurement_saturated,
        );
        match sync {
            Ok(()) => crate::observability::add(
                &mut token.summary.logits_readback_bytes,
                bytes,
                &mut token.summary.measurement_saturated,
            ),
            Err(source) => {
                crate::observability::add(
                    &mut token.summary.logits_readback_bytes_uncertain,
                    bytes,
                    &mut token.summary.measurement_saturated,
                );
                return Err(RuntimeError::LogitsReadback { operation, source });
            }
        }
        let selected = match select_next_token(&host_logits) {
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

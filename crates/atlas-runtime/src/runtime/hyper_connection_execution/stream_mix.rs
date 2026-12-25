use super::*;

impl<B> Runtime<B>
where
    B: HyperConnectionExecutionBackend
        + RmsNormalizationExecutionBackend
        + Bf16RoundingExecutionBackend,
{
    pub(super) fn execute_stream_mix(
        &mut self,
        operation: usize,
        input: OperationInput,
        exec_ns: &mut u128,
        sync_ns: &mut u128,
        saturated: &mut bool,
    ) -> Result<SchedulerActionOutcome, RuntimeError> {
        let contract = || RuntimeError::StreamContract { operation };
        let StreamOperation {
            plan,
            groups,
            routed,
            ..
        } = match self.stream_operation_plan(operation) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let (plan, group) = match (plan, groups.as_slice(), routed) {
            (Some(plan), [group], false) => (plan, *group),
            _ => return Err(contract()),
        };
        let (execution, streams_id, pre_mix) = match self.pre_mix_of(operation, plan, input) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let kind = match self.plan.operations().get(operation) {
            Some(op) => op.kind().clone(),
            None => return Err(contract()),
        };
        let (layer, site) = match kind {
            OperationKind::StreamMix { layer, site } => (layer, site),
            _ => return Err(contract()),
        };
        let (rows, hidden) = (u64::from(plan.streams()), plan.hidden());
        let weights = match self.locate_stream_weights(
            operation,
            group,
            &GroupShape {
                kind: WeightGroupKind::HyperConnection { layer, site },
                matrix_rows: plan.mix_features(),
                flat: plan.stream_features(),
                scale_len: 3,
                hidden: Some(hidden),
            },
        ) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let (norm_tensor, norm_dtype) = match weights.norm {
            Some(value) => value,
            None => return Err(contract()),
        };
        let geometry = match HyperConnectionGeometry::new(
            rows,
            hidden,
            plan.sinkhorn_iterations(),
            plan.norm_eps(),
            plan.hc_eps(),
        ) {
            Ok(value) => value,
            Err(source) => {
                return Err(Self::stream_failure(
                    operation,
                    NumericalExecutionOperation::Execute,
                    source,
                ));
            }
        };
        for result in [
            self.check_carried_mix(operation, pre_mix, geometry),
            stream_rows_view(&self.activation_store, operation, streams_id, rows, hidden)
                .map(|_| ()),
            stream_weight_view(
                &self.weights.device_store,
                self.device_memory.device().id(),
                operation,
                group,
                weights.hc_fn,
                geometry.weight_bytes(),
                4,
            )
            .map(|_| ()),
            stream_weight_view(
                &self.weights.device_store,
                self.device_memory.device().id(),
                operation,
                group,
                weights.base,
                geometry.base_bytes(),
                4,
            )
            .map(|_| ()),
            stream_weight_view(
                &self.weights.device_store,
                self.device_memory.device().id(),
                operation,
                group,
                weights.scale,
                geometry.scale_bytes(),
                4,
            )
            .map(|_| ()),
            stream_weight_view(
                &self.weights.device_store,
                self.device_memory.device().id(),
                operation,
                group,
                norm_tensor,
                hidden
                    * if norm_dtype == StoredDType::Bf16 {
                        2
                    } else {
                        4
                    },
                if norm_dtype == StoredDType::Bf16 {
                    2
                } else {
                    4
                },
            )
            .map(|_| ()),
        ] {
            match result {
                Ok(()) => {}
                Err(error) => return Err(error),
            }
        }

        let coefficient_bytes = geometry.coefficient_bytes();
        let (coefficients, mut staged) = match self.stage_stream_activation(
            operation,
            [1, geometry.coefficient_features()],
            coefficient_bytes,
        ) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let step = self.run_hyper_connection_coefficients(
            operation,
            streams_id,
            group,
            &weights,
            geometry,
            &mut staged,
            exec_ns,
            sync_ns,
            saturated,
        );
        match step {
            Ok(()) => {}
            Err(primary) => {
                return Err(cleanup_staged_activation(
                    &mut self.activation_store,
                    &mut self.device_memory,
                    coefficients,
                    staged,
                    primary,
                    execution,
                    operation,
                ));
            }
        }
        match self.commit_stream_activation(operation, execution, coefficients, staged) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }

        let y = match self.publish_mixed_row(
            operation,
            execution,
            streams_id,
            (pre_mix, coefficients),
            geometry,
            exec_ns,
            sync_ns,
            saturated,
        ) {
            Ok(value) => value,
            Err(primary) => return Err(self.roll_back_stream_mix(&[coefficients], primary)),
        };

        let (mixed, staged) = match self.stage_site_norm(
            operation,
            execution,
            y,
            group,
            norm_tensor,
            norm_dtype,
            hidden,
            plan.site_norm_eps(),
            exec_ns,
            sync_ns,
            saturated,
        ) {
            Ok(value) => value,
            Err(primary) => return Err(self.roll_back_stream_mix(&[y, coefficients], primary)),
        };
        if let Err(retirement) = self.evict_activation(y) {
            // `y` left the store before its release failed, so only the
            // coefficients remain to roll back; the staged row is released.
            let combined = cleanup_staged_activation(
                &mut self.activation_store,
                &mut self.device_memory,
                mixed,
                staged,
                retirement,
                execution,
                operation,
            );
            return Err(self.roll_back_stream_mix(&[coefficients], combined));
        }
        match self.commit_stream_activation(operation, execution, mixed, staged) {
            Ok(()) => Ok(SchedulerActionOutcome::StreamMixed {
                operation_index: operation,
                mixed,
                coefficients,
                hidden,
                coefficient_features: geometry.coefficient_features(),
            }),
            Err(primary) => Err(self.roll_back_stream_mix(&[coefficients], primary)),
        }
    }

    pub(super) fn roll_back_stream_mix(
        &mut self,
        committed: &[ActivationId],
        primary: RuntimeError,
    ) -> RuntimeError {
        let mut error = primary;
        for activation in committed {
            if let Err(secondary) = self.evict_activation(*activation) {
                error = RuntimeError::ForwardCleanup {
                    primary: Box::new(error),
                    secondary: Box::new(secondary),
                };
            }
        }
        error
    }

    /// Under a BF16 output-rounding policy, rounds `elements` F32 values of the
    /// staged output in place; a no-op otherwise. The reference returns BF16
    /// from `hc_pre`, the site norm, `hc_post` and `hc_head`.
    pub(super) fn round_stream_output(
        &mut self,
        operation: usize,
        staged: &mut StagedDeviceActivation<B::Allocation>,
        elements: u64,
        exec_ns: &mut u128,
        sync_ns: &mut u128,
        saturated: &mut bool,
    ) -> Result<(), RuntimeError> {
        if !self.rounds_to_bf16() {
            return Ok(());
        }
        let allocation = match staged.allocation_mut(0) {
            Some(value) => value,
            None => return Err(RuntimeError::StreamContract { operation }),
        };
        let defer = self.defers_wait(operation);
        let mut timing = Timing {
            execution: exec_ns,
            synchronization: sync_ns,
            saturated,
            defer,
        };
        match round_bf16_in_place(
            &mut self.device_memory,
            allocation,
            0,
            elements,
            &mut timing,
        ) {
            Ok(()) => Ok(()),
            Err(failure) => {
                let (phase, source) = failure.into_parts();
                Err(Self::stream_failure(operation, phase, source))
            }
        }
    }

    #[allow(clippy::too_many_arguments, reason = "explicit operation context")]
    pub(super) fn publish_hyper_connection_mix(
        &mut self,
        operation: usize,
        execution: ExecutionContext,
        streams_id: ActivationId,
        coefficients_id: ActivationId,
        geometry: HyperConnectionGeometry,
        exec_ns: &mut u128,
        sync_ns: &mut u128,
        saturated: &mut bool,
    ) -> Result<ActivationId, RuntimeError> {
        let (y, mut staged) = match self.stage_stream_activation(
            operation,
            [1, geometry.hidden()],
            geometry.hidden_bytes(),
        ) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let step = self.run_hyper_connection_mix(
            operation,
            streams_id,
            coefficients_id,
            geometry,
            &mut staged,
            exec_ns,
            sync_ns,
            saturated,
        );
        match step {
            Ok(()) => {}
            Err(primary) => {
                return Err(cleanup_staged_activation(
                    &mut self.activation_store,
                    &mut self.device_memory,
                    y,
                    staged,
                    primary,
                    execution,
                    operation,
                ));
            }
        }
        match self.commit_stream_activation(operation, execution, y, staged) {
            Ok(()) => Ok(y),
            Err(error) => Err(error),
        }
    }
}

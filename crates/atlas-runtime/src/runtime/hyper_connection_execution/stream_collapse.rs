use super::*;

impl<B> Runtime<B>
where
    B: HyperConnectionExecutionBackend
        + RmsNormalizationExecutionBackend
        + Bf16RoundingExecutionBackend,
{
    pub(super) fn execute_stream_collapse(
        &mut self,
        operation: usize,
        input: OperationInput,
        exec_ns: &mut u128,
        sync_ns: &mut u128,
        saturated: &mut bool,
    ) -> Result<SchedulerActionOutcome, RuntimeError> {
        let contract = || RuntimeError::StreamContract { operation };
        if let Some(operation_plan) = self.plan.operations().get(operation)
            && operation_plan.carried_stream_collapse().is_some()
        {
            return self.execute_carried_collapse(operation, input, exec_ns, sync_ns, saturated);
        }
        let StreamOperation {
            collapse: plan,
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
        let (execution, streams_id) = match input {
            OperationInput::Activation {
                execution,
                activation,
            } => (execution, activation),
            _ => return Err(contract()),
        };
        let (rows, hidden) = (u64::from(plan.streams()), plan.hidden());
        let weights = match self.locate_stream_weights(
            operation,
            group,
            &GroupShape {
                kind: WeightGroupKind::StreamCollapse,
                matrix_rows: rows,
                flat: plan.stream_features(),
                scale_len: 1,
                hidden: None,
            },
        ) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let geometry =
            match StreamCollapseGeometry::new(rows, hidden, plan.norm_eps(), plan.hc_eps()) {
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
        ] {
            match result {
                Ok(()) => {}
                Err(error) => return Err(error),
            }
        }
        let (activation, mut staged) =
            match self.stage_stream_activation(operation, [1, hidden], geometry.output_bytes()) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
        let step = self.run_hyper_connection_head(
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
                    activation,
                    staged,
                    primary,
                    execution,
                    operation,
                ));
            }
        }
        match self.commit_stream_activation(operation, execution, activation, staged) {
            Ok(()) => Ok(SchedulerActionOutcome::Executed {
                operation_index: operation,
                activation,
                logical_dtype: StoredDType::F32,
                shape: [1, hidden],
                byte_len: geometry.output_bytes(),
            }),
            Err(error) => Err(error),
        }
    }

    #[allow(clippy::too_many_arguments, reason = "explicit operation context")]
    fn run_hyper_connection_head(
        &mut self,
        operation: usize,
        streams_id: ActivationId,
        group: WeightGroupId,
        weights: &StreamWeights,
        geometry: StreamCollapseGeometry,
        staged: &mut StagedDeviceActivation<B::Allocation>,
        exec_ns: &mut u128,
        sync_ns: &mut u128,
        saturated: &mut bool,
    ) -> Result<(), RuntimeError> {
        let streams = match stream_rows_view(
            &self.activation_store,
            operation,
            streams_id,
            geometry.streams(),
            geometry.hidden(),
        ) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let hc_fn = match stream_weight_view(
            &self.weights.device_store,
            self.device_memory.device().id(),
            operation,
            group,
            weights.hc_fn,
            geometry.weight_bytes(),
            4,
        ) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let base = match stream_weight_view(
            &self.weights.device_store,
            self.device_memory.device().id(),
            operation,
            group,
            weights.base,
            geometry.base_bytes(),
            4,
        ) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let scale = match stream_weight_view(
            &self.weights.device_store,
            self.device_memory.device().id(),
            operation,
            group,
            weights.scale,
            geometry.scale_bytes(),
            4,
        ) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let allocation = match staged.allocation_mut(0) {
            Some(value) => value,
            None => return Err(RuntimeError::StreamContract { operation }),
        };
        let output = match DeviceAllocationViewMut::new(allocation, 0, geometry.output_bytes()) {
            Ok(value) => value,
            Err(source) => {
                return Err(Self::stream_failure(
                    operation,
                    NumericalExecutionOperation::Execute,
                    source,
                ));
            }
        };
        let started = Instant::now();
        let result = self
            .device_memory
            .execute_hyper_connection_head(streams, hc_fn, base, scale, geometry, output);
        timed(exec_ns, saturated, started);
        match result {
            Ok(()) => {}
            Err(source) => {
                return Err(Self::stream_failure(
                    operation,
                    NumericalExecutionOperation::Execute,
                    source,
                ));
            }
        }
        let started = Instant::now();
        let defer = self.defers_wait(operation);
        let result = wait_unless_deferred(defer, || self.device_memory.wait());
        timed(sync_ns, saturated, started);
        match result {
            Ok(()) => self.round_stream_output(
                operation,
                staged,
                geometry.hidden(),
                exec_ns,
                sync_ns,
                saturated,
            ),
            Err(source) => Err(Self::stream_failure(
                operation,
                NumericalExecutionOperation::Synchronize,
                source,
            )),
        }
    }
}

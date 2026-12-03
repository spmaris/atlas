use super::*;

impl<B> Runtime<B>
where
    B: HyperConnectionExecutionBackend
        + RmsNormalizationExecutionBackend
        + Bf16RoundingExecutionBackend,
{
    pub(super) fn execute_stream_combine(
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
        let plan = match (plan, groups.is_empty(), routed) {
            (Some(plan), true, false) => plan,
            _ => return Err(contract()),
        };
        let (execution, streams_id, coefficients_id, sublayer_id) = match input {
            OperationInput::StreamCombine {
                execution,
                streams,
                coefficients,
                sublayer,
            } => (execution, streams, coefficients, sublayer),
            _ => return Err(contract()),
        };
        let geometry = match HyperConnectionGeometry::new(
            u64::from(plan.streams()),
            plan.hidden(),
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
            stream_rows_view(
                &self.activation_store,
                operation,
                streams_id,
                geometry.streams(),
                geometry.hidden(),
            )
            .map(|_| ()),
            stream_row_view(
                &self.activation_store,
                self.device_memory.device().id(),
                operation,
                coefficients_id,
                geometry.coefficient_features(),
            )
            .map(|_| ()),
            stream_row_view(
                &self.activation_store,
                self.device_memory.device().id(),
                operation,
                sublayer_id,
                geometry.hidden(),
            )
            .map(|_| ()),
        ] {
            match result {
                Ok(()) => {}
                Err(error) => return Err(error),
            }
        }
        let (activation, mut staged) = match self.stage_stream_activation(
            operation,
            [geometry.streams(), geometry.hidden()],
            geometry.stream_bytes(),
        ) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let step = self.run_hyper_connection_post(
            operation,
            [streams_id, coefficients_id, sublayer_id],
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
                shape: [geometry.streams(), geometry.hidden()],
                byte_len: geometry.stream_bytes(),
            }),
            Err(error) => Err(error),
        }
    }

    #[allow(clippy::too_many_arguments, reason = "explicit operation context")]
    fn run_hyper_connection_post(
        &mut self,
        operation: usize,
        [streams_id, coefficients_id, sublayer_id]: [ActivationId; 3],
        geometry: HyperConnectionGeometry,
        staged: &mut StagedDeviceActivation<B::Allocation>,
        exec_ns: &mut u128,
        sync_ns: &mut u128,
        saturated: &mut bool,
    ) -> Result<(), RuntimeError> {
        let residual = match stream_rows_view(
            &self.activation_store,
            operation,
            streams_id,
            geometry.streams(),
            geometry.hidden(),
        ) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let coefficients = match stream_row_view(
            &self.activation_store,
            self.device_memory.device().id(),
            operation,
            coefficients_id,
            geometry.coefficient_features(),
        ) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let sublayer = match stream_row_view(
            &self.activation_store,
            self.device_memory.device().id(),
            operation,
            sublayer_id,
            geometry.hidden(),
        ) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let allocation = match staged.allocation_mut(0) {
            Some(value) => value,
            None => return Err(RuntimeError::StreamContract { operation }),
        };
        let output = match DeviceAllocationViewMut::new(allocation, 0, geometry.stream_bytes()) {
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
        let result = self.device_memory.execute_hyper_connection_post(
            sublayer,
            residual,
            coefficients,
            geometry,
            output,
        );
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
        let result = wait_unless_deferred(defer, || {
            self.device_memory.synchronize_hyper_connection_post()
        });
        timed(sync_ns, saturated, started);
        match result {
            Ok(()) => self.round_stream_output(
                operation,
                staged,
                geometry.stream_bytes() / 4,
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

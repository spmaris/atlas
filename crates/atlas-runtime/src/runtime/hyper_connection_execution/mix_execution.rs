use super::*;

impl<B> Runtime<B>
where
    B: HyperConnectionExecutionBackend
        + RmsNormalizationExecutionBackend
        + Bf16RoundingExecutionBackend,
{
    #[allow(clippy::too_many_arguments, reason = "explicit operation context")]
    pub(super) fn run_hyper_connection_coefficients(
        &mut self,
        operation: usize,
        streams_id: ActivationId,
        group: WeightGroupId,
        weights: &StreamWeights,
        geometry: HyperConnectionGeometry,
        staged: &mut StagedDeviceActivation<B::Allocation>,
        exec_ns: &mut u128,
        sync_ns: &mut u128,
        saturated: &mut bool,
    ) -> Result<(), RuntimeError> {
        let device = self.device_memory.device().id();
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
            &self.device_store,
            device,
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
            &self.device_store,
            device,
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
            &self.device_store,
            device,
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
        let coefficients =
            match DeviceAllocationViewMut::new(allocation, 0, geometry.coefficient_bytes()) {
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
        let result = self.device_memory.execute_hyper_connection_coefficients(
            streams,
            hc_fn,
            base,
            scale,
            geometry,
            coefficients,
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
            self.device_memory
                .synchronize_hyper_connection_coefficients()
        });
        timed(sync_ns, saturated, started);
        match result {
            Ok(()) => Ok(()),
            Err(source) => Err(Self::stream_failure(
                operation,
                NumericalExecutionOperation::Synchronize,
                source,
            )),
        }
    }

    #[allow(clippy::too_many_arguments, reason = "explicit operation context")]
    pub(super) fn run_hyper_connection_mix(
        &mut self,
        operation: usize,
        streams_id: ActivationId,
        coefficients_id: ActivationId,
        geometry: HyperConnectionGeometry,
        staged: &mut StagedDeviceActivation<B::Allocation>,
        exec_ns: &mut u128,
        sync_ns: &mut u128,
        saturated: &mut bool,
    ) -> Result<(), RuntimeError> {
        let device = self.device_memory.device().id();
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
        let coefficients = match stream_row_view(
            &self.activation_store,
            device,
            operation,
            coefficients_id,
            geometry.coefficient_features(),
        ) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let allocation = match staged.allocation_mut(0) {
            Some(value) => value,
            None => return Err(RuntimeError::StreamContract { operation }),
        };
        let mixed = match DeviceAllocationViewMut::new(allocation, 0, geometry.hidden_bytes()) {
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
        let result =
            self.device_memory
                .execute_hyper_connection_mix(streams, coefficients, geometry, mixed);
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
            self.device_memory.synchronize_hyper_connection_mix()
        });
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

    /// Reserves and fills the site-normalized row from the committed `y`, and
    /// returns it still staged. A failure releases the staged row before
    /// returning, so the caller only rolls back committed activations.
    #[allow(clippy::too_many_arguments, reason = "explicit operation context")]
    pub(super) fn stage_site_norm(
        &mut self,
        operation: usize,
        execution: ExecutionContext,
        y: ActivationId,
        group: WeightGroupId,
        norm_tensor: TensorId,
        norm_dtype: StoredDType,
        hidden: u64,
        epsilon: f32,
        exec_ns: &mut u128,
        sync_ns: &mut u128,
        saturated: &mut bool,
    ) -> Result<(ActivationId, StagedDeviceActivation<B::Allocation>), RuntimeError> {
        let hidden_bytes = match hidden.checked_mul(4) {
            Some(value) => value,
            None => return Err(RuntimeError::StreamContract { operation }),
        };
        let (mixed, mut staged) =
            match self.stage_stream_activation(operation, [1, hidden], hidden_bytes) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
        let device = self.device_memory.device().id();
        let (norm_bytes, alignment) = if norm_dtype == StoredDType::Bf16 {
            (hidden * 2, 2)
        } else {
            (hidden_bytes, 4)
        };
        let step = {
            let input = match stream_row_view(&self.activation_store, device, operation, y, hidden)
            {
                Ok(value) => value,
                Err(error) => {
                    return Err(cleanup_staged_activation(
                        &mut self.activation_store,
                        &mut self.device_memory,
                        mixed,
                        staged,
                        error,
                        execution,
                        operation,
                    ));
                }
            };
            let weight = match stream_weight_view(
                &self.device_store,
                device,
                operation,
                group,
                norm_tensor,
                norm_bytes,
                alignment,
            ) {
                Ok(value) => value,
                Err(error) => {
                    return Err(cleanup_staged_activation(
                        &mut self.activation_store,
                        &mut self.device_memory,
                        mixed,
                        staged,
                        error,
                        execution,
                        operation,
                    ));
                }
            };
            match staged.allocation_mut(0) {
                Some(allocation) => match DeviceAllocationViewMut::new(allocation, 0, hidden_bytes)
                {
                    Ok(output) => {
                        let started = Instant::now();
                        let result = self.device_memory.execute_rms_normalization(
                            input, weight, hidden, norm_dtype, epsilon, output,
                        );
                        timed(exec_ns, saturated, started);
                        match result {
                            Ok(()) => {
                                let started = Instant::now();
                                let defer = self.defers_wait(operation);
                                let result = wait_unless_deferred(defer, || {
                                    self.device_memory.synchronize_rms_normalization()
                                });
                                timed(sync_ns, saturated, started);
                                match result {
                                    Ok(()) => Ok(()),
                                    Err(source) => Err(Self::stream_failure(
                                        operation,
                                        NumericalExecutionOperation::Synchronize,
                                        source,
                                    )),
                                }
                            }
                            Err(source) => Err(Self::stream_failure(
                                operation,
                                NumericalExecutionOperation::Execute,
                                source,
                            )),
                        }
                    }
                    Err(source) => Err(Self::stream_failure(
                        operation,
                        NumericalExecutionOperation::Execute,
                        source,
                    )),
                },
                None => Err(RuntimeError::StreamContract { operation }),
            }
        };
        let step = match step {
            Ok(()) => self.round_stream_output(
                operation,
                &mut staged,
                hidden,
                exec_ns,
                sync_ns,
                saturated,
            ),
            Err(error) => Err(error),
        };
        match step {
            Ok(()) => Ok((mixed, staged)),
            Err(primary) => Err(cleanup_staged_activation(
                &mut self.activation_store,
                &mut self.device_memory,
                mixed,
                staged,
                primary,
                execution,
                operation,
            )),
        }
    }
}

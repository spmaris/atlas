use super::*;

impl<B: LinearExecutionBackend> Runtime<B> {
    pub(super) fn execute_linear_operation(
        &mut self,
        operation_index: usize,
        input: OperationInput,
        started: Instant,
        measurements: &mut crate::observability::ExecutionMeasurements,
    ) -> Result<SchedulerActionOutcome, RuntimeError> {
        let checked = match self.validate_linear(operation_index, input) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let activation = match self.activation_store.reserve(checked.output_bytes) {
            Ok(value) => value,
            Err(ActivationStoreError::CapacityExceeded { .. }) => {
                return Err(RuntimeError::InsufficientActivationCapacity {
                    required: checked.output_bytes,
                    available: self.activation_store.available_bytes(),
                });
            }
            Err(source) => {
                return Err(RuntimeError::ActivationStore {
                    activation: ActivationId::new(0),
                    source,
                });
            }
        };
        let allocation = match self
            .device_memory
            .allocate_device_bytes(checked.output_bytes)
        {
            Ok(value) => value,
            Err(source) => {
                return Err(cancel_activation_reservation(
                    &mut self.activation_store,
                    activation,
                    RuntimeError::ActivationAllocation { activation, source },
                ));
            }
        };
        let mut staged = StagedDeviceActivation::new(
            activation,
            StoredDType::F32,
            vec![1, checked.rows],
            checked.output_bytes,
            self.device_memory.device().id(),
            DeviceActivationSpan::new(0, 0, checked.output_bytes),
        );
        staged.push_allocation(allocation, checked.output_bytes);
        // Stores remain borrowed throughout backend execution and synchronization.
        // The only mutable activation is the unpublished staged output.
        let execution_result =
            self.execute_staged_linear(operation_index, &checked, &mut staged, measurements);
        match execution_result {
            Ok(()) => {}
            Err(primary) => {
                return Err(cleanup_staged_activation(
                    &mut self.activation_store,
                    &mut self.device_memory,
                    activation,
                    staged,
                    primary,
                    input.execution(),
                    operation_index,
                ));
            }
        }
        match self.activation_store.commit(activation, staged) {
            Ok(()) => {}
            Err(failure) => {
                let (source, staged) = failure.into_parts();
                return Err(cleanup_staged_activation(
                    &mut self.activation_store,
                    &mut self.device_memory,
                    activation,
                    staged,
                    RuntimeError::ActivationStore { activation, source },
                    input.execution(),
                    operation_index,
                ));
            }
        }
        let execution = input.execution();
        tracing::info!(
            execution_trace_id=execution.execution_trace_id().value(),
            token_id=execution.token_id().value(), token_position=execution.token_position().value(),
            operation_index, input_activation_id=checked.input.value(), activation_id=activation.value(),
            group_id=checked.group.value(), tensor_id=checked.tensor.value(),
            input_features=checked.columns, output_features=checked.rows,
            weight_dtype=?checked.dtype, output_dtype=?StoredDType::F32, output_bytes=checked.output_bytes,
            backend_kind=self.device_memory.device().backend().name(), device_ordinal=self.device_memory.device().ordinal(),
            elapsed_microseconds=elapsed_microseconds(started), result="completed", "linear execution completed"
        );
        Ok(SchedulerActionOutcome::Executed {
            operation_index,
            activation,
            logical_dtype: StoredDType::F32,
            shape: [1, checked.rows],
            byte_len: checked.output_bytes,
        })
    }
}

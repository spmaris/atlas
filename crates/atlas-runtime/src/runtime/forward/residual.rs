use super::*;

struct CheckedResidual {
    left: ActivationId,
    right: ActivationId,
    hidden_size: u64,
    output_bytes: u64,
}

impl<B: DeviceMemoryBackend> Runtime<B> {
    fn validate_residual(
        &self,
        operation: usize,
        input: OperationInput,
    ) -> Result<CheckedResidual, RuntimeError> {
        let op = match self.plan.operations().get(operation) {
            Some(value) => value,
            None => {
                return Err(RuntimeError::Scheduler(
                    crate::SchedulerError::UnknownOperation {
                        operation_index: operation,
                    },
                ));
            }
        };
        if !matches!(op.kind(), OperationKind::Residual { .. })
            || op.required_weight_groups().len() != 0
            || op.routed_weight_groups().is_some()
        {
            return Err(RuntimeError::ResidualContract { operation });
        }
        let (left, right) = match input {
            OperationInput::Residual { left, right, .. } => (left, right),
            _ => return Err(RuntimeError::ResidualContract { operation }),
        };
        let device = self.device_memory.device().id();
        let (_, hidden_size, output_bytes) = match activation_view_1d(
            &self.activation_store,
            left,
            None,
            device,
            || RuntimeError::ResidualContract { operation },
            |source| RuntimeError::ResidualBackend {
                operation,
                phase: NumericalExecutionOperation::Execute,
                source,
            },
        ) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        match activation_view_1d(
            &self.activation_store,
            right,
            Some(hidden_size),
            device,
            || RuntimeError::ResidualContract { operation },
            |source| RuntimeError::ResidualBackend {
                operation,
                phase: NumericalExecutionOperation::Execute,
                source,
            },
        ) {
            Ok(_) => {}
            Err(error) => return Err(error),
        }
        Ok(CheckedResidual {
            left,
            right,
            hidden_size,
            output_bytes,
        })
    }
}

impl<B: ResidualExecutionBackend> Runtime<B> {
    pub fn execute_residual_scheduler_action(
        &mut self,
        action: SchedulerAction,
    ) -> Result<SchedulerActionOutcome, RuntimeError> {
        match action {
            action @ (SchedulerAction::EnsureHost { .. }
            | SchedulerAction::EnsureDevice { .. }
            | SchedulerAction::PrepareSelectedGroup { .. }
            | SchedulerAction::ExecuteRouted { .. }) => self.execute_scheduler_action(action),
            SchedulerAction::Execute {
                operation_index,
                input,
            } => {
                let mut exec_ns = 0_u128;
                let mut sync_ns = 0_u128;
                let mut saturated = false;
                self.execute_residual_measured(
                    operation_index,
                    input,
                    &mut exec_ns,
                    &mut sync_ns,
                    &mut saturated,
                )
            }
        }
    }

    pub(super) fn execute_residual_measured(
        &mut self,
        operation: usize,
        input: OperationInput,
        execution_nanoseconds: &mut u128,
        synchronization_nanoseconds: &mut u128,
        measurement_saturated: &mut bool,
    ) -> Result<SchedulerActionOutcome, RuntimeError> {
        let checked = match self.validate_residual(operation, input) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let execution = input.execution();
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
        let device = self.device_memory.device().id();
        let mut staged = StagedDeviceActivation::new(
            activation,
            StoredDType::F32,
            vec![1, checked.hidden_size],
            checked.output_bytes,
            device,
            DeviceActivationSpan::new(0, 0, checked.output_bytes),
        );
        staged.push_allocation(allocation, checked.output_bytes);
        let step_result = self.run_staged_residual(
            operation,
            &checked,
            &mut staged,
            execution_nanoseconds,
            synchronization_nanoseconds,
            measurement_saturated,
        );
        match step_result {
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
                    execution,
                    operation,
                ));
            }
        }
        Ok(SchedulerActionOutcome::Executed {
            operation_index: operation,
            activation,
            logical_dtype: StoredDType::F32,
            shape: [1, checked.hidden_size],
            byte_len: checked.output_bytes,
        })
    }

    fn run_staged_residual(
        &mut self,
        operation: usize,
        checked: &CheckedResidual,
        staged: &mut StagedDeviceActivation<B::Allocation>,
        execution_nanoseconds: &mut u128,
        synchronization_nanoseconds: &mut u128,
        measurement_saturated: &mut bool,
    ) -> Result<(), RuntimeError> {
        let device = self.device_memory.device().id();
        let (left_view, _, _) = match activation_view_1d(
            &self.activation_store,
            checked.left,
            Some(checked.hidden_size),
            device,
            || RuntimeError::ResidualContract { operation },
            |source| RuntimeError::ResidualBackend {
                operation,
                phase: NumericalExecutionOperation::Execute,
                source,
            },
        ) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let (right_view, _, _) = match activation_view_1d(
            &self.activation_store,
            checked.right,
            Some(checked.hidden_size),
            device,
            || RuntimeError::ResidualContract { operation },
            |source| RuntimeError::ResidualBackend {
                operation,
                phase: NumericalExecutionOperation::Execute,
                source,
            },
        ) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let output_allocation = match staged.allocation_mut(0) {
            Some(value) => value,
            None => return Err(RuntimeError::ResidualContract { operation }),
        };
        let output_view =
            match DeviceAllocationViewMut::new(output_allocation, 0, checked.output_bytes) {
                Ok(value) => value,
                Err(source) => {
                    return Err(RuntimeError::ResidualBackend {
                        operation,
                        phase: NumericalExecutionOperation::Execute,
                        source,
                    });
                }
            };
        let started = Instant::now();
        let exec = self.device_memory.execute_residual_add(
            left_view,
            right_view,
            checked.hidden_size,
            output_view,
        );
        crate::observability::add_time(
            execution_nanoseconds,
            started.elapsed().as_nanos(),
            measurement_saturated,
        );
        match exec {
            Ok(()) => {}
            Err(source) => {
                return Err(RuntimeError::ResidualBackend {
                    operation,
                    phase: NumericalExecutionOperation::Execute,
                    source,
                });
            }
        }
        let started = Instant::now();
        let sync = self.device_memory.synchronize_residual();
        crate::observability::add_time(
            synchronization_nanoseconds,
            started.elapsed().as_nanos(),
            measurement_saturated,
        );
        match sync {
            Ok(()) => Ok(()),
            Err(source) => Err(RuntimeError::ResidualBackend {
                operation,
                phase: NumericalExecutionOperation::Synchronize,
                source,
            }),
        }
    }
}

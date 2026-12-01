use super::*;

struct CheckedFinalNormalization {
    input: ActivationId,
    group: WeightGroupId,
    tensor: TensorId,
    dtype: StoredDType,
    plan: RmsNormalizationPlan,
    output_bytes: u64,
}

impl<B: DeviceMemoryBackend> Runtime<B> {
    fn validate_final_normalization(
        &self,
        operation: usize,
        input: OperationInput,
    ) -> Result<CheckedFinalNormalization, RuntimeError> {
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
        let plan = match (op.kind(), op.normalization()) {
            (OperationKind::FinalNormalization, Some(NormalizationPlan::Rms(plan))) => plan,
            _ => return Err(RuntimeError::NormalizationContract { operation }),
        };
        let activation = match input {
            OperationInput::Activation { activation, .. } => activation,
            _ => return Err(RuntimeError::NormalizationContract { operation }),
        };
        if op.routed_weight_groups().is_some() {
            return Err(RuntimeError::NormalizationContract { operation });
        }
        let mut required = op.required_weight_groups();
        let group = match required.next() {
            Some(value) if required.next().is_none() => value,
            _ => return Err(RuntimeError::NormalizationContract { operation }),
        };
        let expected = match self.expected_groups.get(&group) {
            Some(value) => value,
            None => return Err(RuntimeError::UnknownWeightGroup { group }),
        };
        if expected.kind != WeightGroupKind::Normalization || expected.tensors.len() != 1 {
            return Err(RuntimeError::NormalizationContract { operation });
        }
        let tensor = &expected.tensors[0];
        if tensor.role != TensorRole::Normalization
            || tensor.shape != [plan.hidden_size()]
            || !matches!(tensor.stored_dtype, StoredDType::F32 | StoredDType::Bf16)
        {
            return Err(RuntimeError::NormalizationContract { operation });
        }
        let state = match self.residency.state(group) {
            Some(value) => value,
            None => return Err(RuntimeError::UnknownWeightGroup { group }),
        };
        if state.device() != TierState::Resident {
            return Err(RuntimeError::DeviceStateNotReady {
                group,
                device: state.device(),
            });
        }
        match self.device_store.validate_complete_group(
            group,
            &expected.tensor_ids,
            expected.byte_len,
        ) {
            Ok(()) => {}
            Err(source) => {
                return Err(RuntimeError::DeviceStoreContentsMismatch {
                    group,
                    device: state.device(),
                    source,
                });
            }
        }
        let stored_group = match self.device_store.group(group) {
            Some(value) => value,
            None => {
                return Err(RuntimeError::DeviceStoreResidencyMismatch {
                    group,
                    device: state.device(),
                    store_present: false,
                });
            }
        };
        let stored_tensor = match stored_group.tensor(tensor.id) {
            Some(value) => value,
            None => return Err(RuntimeError::NormalizationContract { operation }),
        };
        let device = self.device_memory.device().id();
        if stored_tensor.role() != TensorRole::Normalization
            || stored_tensor.shape() != tensor.shape
            || stored_tensor.stored_dtype() != tensor.stored_dtype
            || stored_tensor.byte_len() != tensor.byte_len
            || stored_tensor.device_id() != device
        {
            return Err(RuntimeError::NormalizationContract { operation });
        }
        let weight_view = match weight_view_1d(&self.device_store, group, tensor.id, operation) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let align = if tensor.stored_dtype == StoredDType::Bf16 {
            2
        } else {
            4
        };
        if weight_view.device_id() != device
            || weight_view.length() != tensor.byte_len
            || !weight_view.offset().is_multiple_of(align)
        {
            return Err(RuntimeError::NormalizationContract { operation });
        }
        let (_, _, output_bytes) = match activation_view_1d(
            &self.activation_store,
            activation,
            Some(plan.hidden_size()),
            device,
            || RuntimeError::NormalizationContract { operation },
            |source| RuntimeError::NormalizationBackend {
                operation,
                phase: NumericalExecutionOperation::Execute,
                source,
            },
        ) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        Ok(CheckedFinalNormalization {
            input: activation,
            group,
            tensor: tensor.id,
            dtype: tensor.stored_dtype,
            plan,
            output_bytes,
        })
    }
}

impl<B: RmsNormalizationExecutionBackend + Bf16RoundingExecutionBackend> Runtime<B> {
    pub fn execute_final_normalization_scheduler_action(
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
                self.execute_final_normalization_measured(
                    operation_index,
                    input,
                    &mut exec_ns,
                    &mut sync_ns,
                    &mut saturated,
                )
            }
        }
    }

    pub(super) fn execute_final_normalization_measured(
        &mut self,
        operation: usize,
        input: OperationInput,
        execution_nanoseconds: &mut u128,
        synchronization_nanoseconds: &mut u128,
        measurement_saturated: &mut bool,
    ) -> Result<SchedulerActionOutcome, RuntimeError> {
        let checked = match self.validate_final_normalization(operation, input) {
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
            vec![1, checked.plan.hidden_size()],
            checked.output_bytes,
            device,
            DeviceActivationSpan::new(0, 0, checked.output_bytes),
        );
        staged.push_allocation(allocation, checked.output_bytes);
        let step_result = self.run_staged_final_normalization(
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
            shape: [1, checked.plan.hidden_size()],
            byte_len: checked.output_bytes,
        })
    }

    fn run_staged_final_normalization(
        &mut self,
        operation: usize,
        checked: &CheckedFinalNormalization,
        staged: &mut StagedDeviceActivation<B::Allocation>,
        execution_nanoseconds: &mut u128,
        synchronization_nanoseconds: &mut u128,
        measurement_saturated: &mut bool,
    ) -> Result<(), RuntimeError> {
        let device = self.device_memory.device().id();
        let (input_view, _, _) = match activation_view_1d(
            &self.activation_store,
            checked.input,
            Some(checked.plan.hidden_size()),
            device,
            || RuntimeError::NormalizationContract { operation },
            |source| RuntimeError::NormalizationBackend {
                operation,
                phase: NumericalExecutionOperation::Execute,
                source,
            },
        ) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let weight_view =
            match weight_view_1d(&self.device_store, checked.group, checked.tensor, operation) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
        let output_allocation = match staged.allocation_mut(0) {
            Some(value) => value,
            None => return Err(RuntimeError::NormalizationContract { operation }),
        };
        let output_view =
            match DeviceAllocationViewMut::new(output_allocation, 0, checked.output_bytes) {
                Ok(value) => value,
                Err(source) => {
                    return Err(RuntimeError::NormalizationBackend {
                        operation,
                        phase: NumericalExecutionOperation::Execute,
                        source,
                    });
                }
            };
        let started = Instant::now();
        let exec = self.device_memory.execute_rms_normalization(
            input_view,
            weight_view,
            checked.plan.hidden_size(),
            checked.dtype,
            checked.plan.epsilon(),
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
                return Err(RuntimeError::NormalizationBackend {
                    operation,
                    phase: NumericalExecutionOperation::Execute,
                    source,
                });
            }
        }
        let started = Instant::now();
        let sync = self.device_memory.synchronize_rms_normalization();
        crate::observability::add_time(
            synchronization_nanoseconds,
            started.elapsed().as_nanos(),
            measurement_saturated,
        );
        match sync {
            Ok(()) => {}
            Err(source) => {
                return Err(RuntimeError::NormalizationBackend {
                    operation,
                    phase: NumericalExecutionOperation::Synchronize,
                    source,
                });
            }
        }
        // The reference returns BF16 from the final RMS norm.
        if !self.rounds_to_bf16() {
            return Ok(());
        }
        let allocation = match staged.allocation_mut(0) {
            Some(value) => value,
            None => return Err(RuntimeError::NormalizationContract { operation }),
        };
        let mut timing = Timing {
            execution: execution_nanoseconds,
            synchronization: synchronization_nanoseconds,
            saturated: measurement_saturated,
        };
        match round_bf16_in_place(
            &mut self.device_memory,
            allocation,
            0,
            checked.plan.hidden_size(),
            &mut timing,
        ) {
            Ok(()) => Ok(()),
            Err(failure) => {
                let (phase, source) = failure.into_parts();
                Err(RuntimeError::NormalizationBackend {
                    operation,
                    phase,
                    source,
                })
            }
        }
    }
}

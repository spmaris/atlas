use super::*;
use crate::LinearContract;
use atlas_backends::{LinearExecutionBackend, LinearExecutionOperation, LinearGeometry};

pub(super) struct CheckedLinear {
    pub(super) input: ActivationId,
    pub(super) group: WeightGroupId,
    pub(super) tensor: TensorId,
    pub(super) columns: u64,
    pub(super) rows: u64,
    pub(super) dtype: StoredDType,
    pub(super) output_bytes: u64,
}

impl<B: DeviceMemoryBackend> Runtime<B> {
    pub(super) fn validate_linear(
        &self,
        operation_index: usize,
        input: OperationInput,
    ) -> Result<CheckedLinear, RuntimeError> {
        let invalid = |contract| RuntimeError::LinearContract {
            operation: operation_index,
            contract,
        };
        let operation = match self.plan.operations().get(operation_index) {
            Some(value) => value,
            None => {
                return Err(RuntimeError::Scheduler(
                    crate::SchedulerError::UnknownOperation { operation_index },
                ));
            }
        };
        if !matches!(
            operation.kind(),
            OperationKind::LanguageModelHead | OperationKind::Routing { .. }
        ) {
            return Err(RuntimeError::UnsupportedOperation {
                operation: operation_index,
                kind: operation.kind().clone(),
            });
        }
        let input = match input {
            OperationInput::Activation { activation, .. } => activation,
            _ => return Err(invalid(LinearContract::InputKind)),
        };
        if operation.routed_weight_groups().is_some() {
            return Err(invalid(LinearContract::RoutedGroups));
        }
        let mut groups = operation.required_weight_groups();
        let group = match groups.next() {
            Some(value) if groups.next().is_none() => value,
            _ => return Err(invalid(LinearContract::GroupCount)),
        };
        let expected = match self.expected_groups.get(&group) {
            Some(value) => value,
            None => return Err(RuntimeError::UnknownWeightGroup { group }),
        };
        let group_kind = match operation.kind() {
            OperationKind::Routing { layer } => {
                match operation.routing() {
                    Some(
                        atlas_core::RoutingPlan::Dense(_)
                        | atlas_core::RoutingPlan::Scored(_)
                        | atlas_core::RoutingPlan::Hashed(_),
                    ) => {}
                    _ => {
                        return Err(RuntimeError::RoutingContract {
                            operation: operation_index,
                        });
                    }
                }
                WeightGroupKind::Router { layer: *layer }
            }
            _ => WeightGroupKind::LanguageModelHead,
        };
        if expected.kind != group_kind {
            return Err(invalid(LinearContract::GroupKind));
        }
        // A scored or hashed router group also holds its selection bias or hash
        // table; those are host-side selection inputs, not linear operands.
        let selection_members = matches!(
            operation.routing(),
            Some(atlas_core::RoutingPlan::Scored(_) | atlas_core::RoutingPlan::Hashed(_))
        );
        let tensor = if selection_members {
            let mut weights = expected
                .tensors
                .iter()
                .filter(|t| t.role == TensorRole::Weight);
            match (weights.next(), weights.next()) {
                (Some(value), None) => value,
                _ => return Err(invalid(LinearContract::TensorCount)),
            }
        } else {
            if expected.tensors.len() != 1 {
                return Err(invalid(LinearContract::TensorCount));
            }
            let tensor = &expected.tensors[0];
            if tensor.role != TensorRole::Weight {
                return Err(invalid(LinearContract::TensorRole));
            }
            tensor
        };
        if tensor.shape.len() != 2 {
            return Err(invalid(LinearContract::TensorRank));
        }
        let (rows, columns) = (tensor.shape[0], tensor.shape[1]);
        let geometry = match LinearGeometry::new(columns, rows, tensor.stored_dtype) {
            Ok(value) => value,
            Err(source) => {
                return Err(RuntimeError::LinearBackend {
                    operation: operation_index,
                    phase: LinearExecutionOperation::Execute,
                    source,
                });
            }
        };
        if geometry.weight_bytes() != tensor.byte_len {
            return Err(invalid(LinearContract::TensorMetadata));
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
        let stored = match stored_group.tensor(tensor.id) {
            Some(value) => value,
            None => return Err(invalid(LinearContract::TensorMetadata)),
        };
        let device = self.device_memory.device().id();
        if stored.role() != TensorRole::Weight
            || stored.shape() != tensor.shape
            || stored.stored_dtype() != tensor.stored_dtype
            || stored.byte_len() != tensor.byte_len
            || stored.device_id() != device
        {
            return Err(invalid(LinearContract::TensorMetadata));
        }
        let activation = match self.activation_store.activation(input) {
            Some(value) => value,
            None => {
                return Err(RuntimeError::ActivationStore {
                    activation: input,
                    source: ActivationStoreError::UnknownActivation { id: input },
                });
            }
        };
        if activation.logical_dtype() != StoredDType::F32
            || activation.device_id() != device
            || activation.shape().len() != 2
            || activation.shape()[0] != 1
        {
            return Err(invalid(LinearContract::ActivationMetadata));
        }
        if activation.shape()[1] != columns {
            return Err(invalid(LinearContract::InputFeatures));
        }
        if activation.byte_len() != geometry.input_bytes()
            || activation.span().length() != geometry.input_bytes()
        {
            return Err(invalid(LinearContract::ActivationMetadata));
        }
        let owned = match activation
            .allocations()
            .get(activation.span().allocation_index())
        {
            Some(value) => value,
            None => return Err(invalid(LinearContract::ActivationMetadata)),
        };
        if owned.byte_len() != owned.allocation().byte_len() {
            return Err(invalid(LinearContract::ActivationMetadata));
        }
        let input_view = match DeviceAllocationView::new(
            owned.allocation(),
            activation.span().offset(),
            activation.span().length(),
        ) {
            Ok(value) => value,
            Err(source) => {
                return Err(RuntimeError::LinearBackend {
                    operation: operation_index,
                    phase: LinearExecutionOperation::Execute,
                    source,
                });
            }
        };
        if input_view.device_id() != device || !input_view.offset().is_multiple_of(4) {
            return Err(invalid(LinearContract::ActivationMetadata));
        }
        let span = stored.span();
        let weight = match stored_group.allocations().get(span.allocation_index()) {
            Some(value) => value,
            None => return Err(invalid(LinearContract::TensorMetadata)),
        };
        let view =
            match DeviceAllocationView::new(weight.allocation(), span.offset(), span.length()) {
                Ok(value) => value,
                Err(source) => {
                    return Err(RuntimeError::LinearBackend {
                        operation: operation_index,
                        phase: LinearExecutionOperation::Execute,
                        source,
                    });
                }
            };
        if view.device_id() != device
            || view.length() != geometry.weight_bytes()
            || !view
                .offset()
                .is_multiple_of(if tensor.stored_dtype == StoredDType::Bf16 {
                    2
                } else {
                    4
                })
        {
            return Err(invalid(LinearContract::TensorMetadata));
        }
        Ok(CheckedLinear {
            input,
            group,
            tensor: tensor.id,
            columns,
            rows,
            dtype: tensor.stored_dtype,
            output_bytes: geometry.output_bytes(),
        })
    }
}

impl<B: LinearExecutionBackend> Runtime<B> {
    pub fn execute_linear_scheduler_action(
        &mut self,
        action: SchedulerAction,
    ) -> Result<SchedulerActionOutcome, RuntimeError> {
        self.execute_linear_scheduler_action_measured(
            action,
            &mut crate::observability::ExecutionMeasurements::default(),
        )
    }

    pub(super) fn execute_linear_scheduler_action_measured(
        &mut self,
        action: SchedulerAction,
        measurements: &mut crate::observability::ExecutionMeasurements,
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
                if matches!(
                    self.plan
                        .operations()
                        .get(operation_index)
                        .map(|o| o.kind()),
                    Some(OperationKind::Routing { .. })
                ) {
                    return Err(RuntimeError::RoutingExecutionBackendRequired {
                        operation: operation_index,
                    });
                }
                let execution = input.execution();
                let started = Instant::now();
                let result =
                    self.execute_linear_operation(operation_index, input, started, measurements);
                match result {
                    Ok(outcome) => Ok(outcome),
                    Err(error) => {
                        atlas_utils::error!(execution_trace_id=execution.execution_trace_id().value(), token_position=execution.token_position().value(), token_id=execution.token_id().value(), operation_index, backend_kind=self.device_memory.device().backend().name(), device_ordinal=self.device_memory.device().ordinal(), elapsed_microseconds=elapsed_microseconds(started), quarantined_bytes=self.activation_store.quarantined_bytes(), result="failed", error=%error, "linear execution failed");
                        Err(error)
                    }
                }
            }
        }
    }

    fn execute_linear_operation(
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
        atlas_utils::info!(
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

    pub(super) fn execute_staged_linear(
        &mut self,
        operation: usize,
        checked: &CheckedLinear,
        staged: &mut StagedDeviceActivation<B::Allocation>,
        measurements: &mut crate::observability::ExecutionMeasurements,
    ) -> Result<(), RuntimeError> {
        let invalid = |contract| RuntimeError::LinearContract {
            operation,
            contract,
        };
        let activation = match self.activation_store.activation(checked.input) {
            Some(value) => value,
            None => return Err(invalid(LinearContract::ActivationMetadata)),
        };
        let input_span = activation.span();
        let input_allocation = match activation.allocations().get(input_span.allocation_index()) {
            Some(value) => value.allocation(),
            None => return Err(invalid(LinearContract::ActivationMetadata)),
        };
        let group = match self.device_store.group(checked.group) {
            Some(value) => value,
            None => return Err(invalid(LinearContract::TensorMetadata)),
        };
        let tensor = match group.tensor(checked.tensor) {
            Some(value) => value,
            None => return Err(invalid(LinearContract::TensorMetadata)),
        };
        let span = tensor.span();
        let weights = match group.allocations().get(span.allocation_index()) {
            Some(value) => value.allocation(),
            None => return Err(invalid(LinearContract::TensorMetadata)),
        };
        let backend_error = |source| RuntimeError::LinearBackend {
            operation,
            phase: LinearExecutionOperation::Execute,
            source,
        };
        let input = match DeviceAllocationView::new(
            input_allocation,
            input_span.offset(),
            input_span.length(),
        ) {
            Ok(value) => value,
            Err(source) => return Err(backend_error(source)),
        };
        let weights = match DeviceAllocationView::new(weights, span.offset(), span.length()) {
            Ok(value) => value,
            Err(source) => return Err(backend_error(source)),
        };
        let output = match staged.allocation_mut(0) {
            Some(value) => value,
            None => return Err(invalid(LinearContract::ActivationMetadata)),
        };
        let output = match DeviceAllocationViewMut::new(output, 0, checked.output_bytes) {
            Ok(value) => value,
            Err(source) => return Err(backend_error(source)),
        };
        let execution_started = Instant::now();
        let execution_result = self.device_memory.execute_linear_to_f32(
            input,
            weights,
            checked.columns,
            checked.rows,
            checked.dtype,
            output,
        );
        crate::observability::add_time(
            &mut measurements.execution_nanoseconds,
            execution_started.elapsed().as_nanos(),
            &mut measurements.measurement_saturated,
        );
        match execution_result {
            Ok(()) => {}
            Err(source) => return Err(backend_error(source)),
        }
        let synchronization_started = Instant::now();
        let synchronization_result = self.device_memory.synchronize_linear_execution();
        crate::observability::add_time(
            &mut measurements.synchronization_nanoseconds,
            synchronization_started.elapsed().as_nanos(),
            &mut measurements.measurement_saturated,
        );
        match synchronization_result {
            Ok(()) => Ok(()),
            Err(source) => Err(RuntimeError::LinearBackend {
                operation,
                phase: LinearExecutionOperation::Synchronize,
                source,
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use atlas_backends::{
        DeviceMemoryOperation, ReferenceDeviceMemory, ReferenceFaultPlan, ReferenceOperation,
        ReleaseKind,
    };
    use atlas_core::{
        ExecutionContext, ExecutionTraceId, Operation, TensorSpec, TokenId, TokenPosition,
        WeightGroup, WeightGroupMember,
    };

    fn ok<T, E: std::fmt::Debug>(r: Result<T, E>) -> T {
        match r {
            Ok(v) => v,
            Err(e) => panic!("{e:?}"),
        }
    }
    fn execution() -> ExecutionContext {
        ExecutionContext::new(
            ExecutionTraceId::new(91),
            TokenId::new(2),
            TokenPosition::new(5),
        )
    }

    #[test]
    fn memory_only_entry_point_identifies_the_required_linear_boundary() {
        let (_dir, mut r, input) = fixture(ReferenceFaultPlan::new(), 3);
        assert!(matches!(
            r.execute_scheduler_action(SchedulerAction::Execute {
                operation_index: 0,
                input: OperationInput::Activation {
                    execution: execution(),
                    activation: input
                }
            }),
            Err(RuntimeError::LinearExecutionBackendRequired { operation: 0 })
        ));
    }
    fn fixture(
        faults: ReferenceFaultPlan,
        columns: u64,
    ) -> (
        tempfile::TempDir,
        Runtime<ReferenceDeviceMemory>,
        ActivationId,
    ) {
        let dir = ok(tempfile::tempdir());
        let path = dir.path().join("head.safetensors");
        let header = br#"{"head":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header);
        bytes.extend([0; 24]);
        ok(std::fs::write(&path, bytes));
        let plan = ok(ModelPlan::new(
            "head",
            vec![TensorSpec::new(
                TensorId::new(2),
                "head",
                vec![2, 3],
                StoredDType::F32,
                None,
            )],
            vec![WeightGroup::new(
                WeightGroupId::new(2),
                WeightGroupKind::LanguageModelHead,
                vec![WeightGroupMember::new(TensorId::new(2), TensorRole::Weight)],
            )],
            vec![Operation::new(
                OperationKind::LanguageModelHead,
                vec![WeightGroupId::new(2)],
            )],
        ));
        let mut r = ok(Runtime::new(
            plan,
            ok(CheckpointIndex::open(
                atlas_checkpoint::CheckpointSource::SingleFile(path),
            )),
            HostStoreCapacity::new(24),
            ok(RuntimeDeviceCapacity::new(
                DeviceStoreCapacity::new(24),
                ActivationStoreCapacity::new(32),
            )),
            ReferenceDeviceMemory::with_reported_capacity_and_fault_plan(56, faults),
        ));
        let input = ok(r.activation_store.reserve(columns * 4));
        let a = ok(r.device_memory.allocate_device_bytes(columns * 4));
        let mut staged = StagedDeviceActivation::new(
            input,
            StoredDType::F32,
            vec![1, columns],
            columns * 4,
            r.device_memory.device().id(),
            DeviceActivationSpan::new(0, 0, columns * 4),
        );
        staged.push_allocation(a, columns * 4);
        ok(r.activation_store.commit(input, staged));
        for action in ok(r.next_actions(
            0,
            Some(OperationInput::Activation {
                execution: execution(),
                activation: input,
            }),
            None,
        )) {
            if !matches!(action, SchedulerAction::Execute { .. }) {
                ok(r.execute_scheduler_action(action));
            }
        }
        (dir, r, input)
    }
    fn execute(
        r: &mut Runtime<ReferenceDeviceMemory>,
        input: ActivationId,
    ) -> Result<SchedulerActionOutcome, RuntimeError> {
        r.execute_linear_scheduler_action(SchedulerAction::Execute {
            operation_index: 0,
            input: OperationInput::Activation {
                execution: execution(),
                activation: input,
            },
        })
    }

    #[test]
    fn failed_linear_commit_preserves_input_and_primary_error_with_optional_quarantine() {
        for fail_release in [false, true] {
            let faults = if fail_release {
                ReferenceFaultPlan::new().fail_release_on_call(1)
            } else {
                ReferenceFaultPlan::new()
            };
            let (_dir, mut r, input) = fixture(faults, 3);
            let probe = r.device_memory.probe();
            r.activation_store.fail_next_commit_for_test();
            let result = execute(&mut r, input);
            if fail_release {
                assert!(
                    matches!(result,Err(RuntimeError::ActivationCleanup{primary,release:Some(_),..}) if matches!(*primary,RuntimeError::ActivationStore{source:ActivationStoreError::AccountingOverflow,..}))
                );
            } else {
                assert!(matches!(
                    result,
                    Err(RuntimeError::ActivationStore {
                        source: ActivationStoreError::AccountingOverflow,
                        ..
                    })
                ));
            }
            assert!(r.activation_store.activation(input).is_some());
            assert!(
                r.activation_store
                    .activation(ActivationId::new(2))
                    .is_none()
            );
            assert_eq!(r.activation_store.resident_bytes(), 12);
            assert_eq!(r.activation_store.reserved_bytes(), 0);
            assert_eq!(
                r.activation_store.quarantined_bytes(),
                if fail_release { 8 } else { 0 }
            );
            assert!(r.device_store.group(WeightGroupId::new(2)).is_some());
            let timeline = ok(probe.timeline());
            assert_eq!(
                timeline
                    .iter()
                    .filter(|e| e.operation()
                        == ReferenceOperation::Memory(DeviceMemoryOperation::Release)
                        && e.release_kind() != Some(ReleaseKind::DropFallback))
                    .count(),
                1
            );
            assert_eq!(
                timeline
                    .iter()
                    .filter(|e| e.release_kind() == Some(ReleaseKind::DropFallback))
                    .count(),
                usize::from(fail_release)
            );
        }
    }

    #[test]
    fn linear_metadata_rejections_precede_allocation_and_preserve_stores() {
        for case in 0..7 {
            let (_dir, mut r, input) = fixture(ReferenceFaultPlan::new(), 3);
            let expected = r
                .expected_groups
                .get_mut(&WeightGroupId::new(2))
                .expect("head");
            match case {
                0 => expected.kind = WeightGroupKind::Embedding,
                1 => expected.tensors[0].role = TensorRole::Auxiliary,
                2 => expected.tensors[0].shape = vec![6],
                3 => expected.tensors[0].stored_dtype = StoredDType::U8,
                4 => expected.tensors[0].byte_len = 20,
                5 => expected.tensors[0].shape = vec![0, 3],
                6 => expected.tensors.clear(),
                _ => panic!("case"),
            }
            let probe = r.device_memory.probe();
            let before = ok(probe.timeline()).len();
            assert!(execute(&mut r, input).is_err());
            assert_eq!(ok(probe.timeline()).len(), before);
            assert!(r.activation_store.activation(input).is_some());
            assert_eq!(r.activation_store.reserved_bytes(), 0);
            assert!(r.device_store.group(WeightGroupId::new(2)).is_some());
        }
    }

    #[test]
    fn input_feature_mismatch_and_nonresident_weights_do_not_allocate_output() {
        let (_dir, mut r, input) = fixture(ReferenceFaultPlan::new(), 2);
        let probe = r.device_memory.probe();
        let before = ok(probe.timeline()).len();
        assert!(matches!(
            execute(&mut r, input),
            Err(RuntimeError::LinearContract {
                contract: LinearContract::InputFeatures,
                ..
            })
        ));
        assert_eq!(ok(probe.timeline()).len(), before);
        ok(r.evict_device_group(WeightGroupId::new(2)));
        let before = ok(probe.timeline()).len();
        assert!(matches!(
            execute(&mut r, input),
            Err(RuntimeError::DeviceStateNotReady { .. })
        ));
        assert_eq!(ok(probe.timeline()).len(), before);
        assert!(r.activation_store.activation(input).is_some());
    }

    #[test]
    fn linear_shutdown_releases_both_activations_before_weights_even_after_release_failure() {
        let (_dir, mut r, input) = fixture(ReferenceFaultPlan::new().fail_release_on_call(1), 3);
        let probe = r.device_memory.probe();
        ok(execute(&mut r, input));
        let before = ok(probe.timeline()).len();
        drop(r);
        let timeline = ok(probe.timeline());
        let releases: Vec<_> = timeline[before..]
            .iter()
            .filter(|e| {
                e.operation() == ReferenceOperation::Memory(DeviceMemoryOperation::Release)
                    && e.release_kind() != Some(ReleaseKind::DropFallback)
            })
            .map(|e| e.byte_len())
            .collect();
        assert_eq!(releases, [12, 8, 24]);
    }
}

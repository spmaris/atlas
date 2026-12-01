use super::*;
use atlas_backend::{
    ActivationQuantizationExecutionBackend, Bf16RoundingExecutionBackend,
    BlockScaledFp8LinearBackend, KvFakeQuantizationExecutionBackend, LinearExecutionBackend,
    NumericalExecutionOperation, ResidualExecutionBackend, RmsNormalizationExecutionBackend,
    RotaryExecutionBackend, RotaryParameters, SingleTokenAttentionExecutionBackend,
    SinkAttentionExecutionBackend, TailRotaryExecutionBackend,
    UnweightedRmsNormalizationExecutionBackend,
};
use atlas_core::{AttentionPlan, DENSE_ATTENTION_ROLES, DenseAttentionPlan, ExecutionContext};

struct CheckedAttention {
    input: ActivationId,
    group: WeightGroupId,
    plan: DenseAttentionPlan,
    rotary: RotaryParameters,
    weights: [(TensorId, StoredDType); 5],
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::*;
    use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
    use atlas_core::*;
    use {atlas_backend::*, atlas_backend_cpu::*};
    mod fixtures {
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/support/attention.rs"
        ));
    }
    use fixtures::*;
    #[test]
    fn selected_intermediates_match_independent_prefix_oracle() {
        let (_d, mut r) = fixture(80, ReferenceFaultPlan::new());
        let input = prepare(&mut r);
        let execution = context(1);
        let checked = ok(r.validate_attention(
            1,
            OperationInput::Activation {
                execution,
                activation: input,
            },
        ));
        let mut slots = [None; 8];
        let norm = ok(r.attention_intermediate(
            1,
            execution,
            &checked,
            Work::Normalize(input),
            &mut slots,
            0,
            &mut crate::observability::ExecutionMeasurements::default(),
        ));
        assert_eq!(read(&r, norm), bytes(&[1., 2., 3., 4.]));
        let q = ok(r.attention_intermediate(
            1,
            execution,
            &checked,
            Work::Project(norm, 1),
            &mut slots,
            1,
            &mut crate::observability::ExecutionMeasurements::default(),
        ));
        let k = ok(r.attention_intermediate(
            1,
            execution,
            &checked,
            Work::Project(norm, 2),
            &mut slots,
            2,
            &mut crate::observability::ExecutionMeasurements::default(),
        ));
        let v = ok(r.attention_intermediate(
            1,
            execution,
            &checked,
            Work::Project(norm, 3),
            &mut slots,
            3,
            &mut crate::observability::ExecutionMeasurements::default(),
        ));
        assert_eq!(read(&r, q), bytes(&[1., 2., 3., 4.]));
        assert_eq!(read(&r, k), bytes(&[1., 2., 3., 4.]));
        assert_eq!(read(&r, v), bytes(&[2., 4., 6., 8.]));
        ok(r.retire_attention(&mut slots, 0));
        let rq = ok(r.attention_intermediate(
            1,
            execution,
            &checked,
            Work::Rotate(q),
            &mut slots,
            4,
            &mut crate::observability::ExecutionMeasurements::default(),
        ));
        ok(r.retire_attention(&mut slots, 1));
        let rk = ok(r.attention_intermediate(
            1,
            execution,
            &checked,
            Work::Rotate(k),
            &mut slots,
            5,
            &mut crate::observability::ExecutionMeasurements::default(),
        ));
        ok(r.retire_attention(&mut slots, 2));
        for id in [rq, rk] {
            for (actual, expected) in read(&r, id)
                .chunks_exact(4)
                .zip([-1.1426396, 1.9220755, -1.744977, 4.6856217])
            {
                assert!((f32::from_le_bytes(ok(actual.try_into())) - expected).abs() < 1e-6);
            }
        }
        let context = ok(r.attention_intermediate(
            1,
            execution,
            &checked,
            Work::Attend(rq, rk, v),
            &mut slots,
            6,
            &mut crate::observability::ExecutionMeasurements::default(),
        ));
        assert_eq!(read(&r, context), bytes(&[2., 4., 6., 8.]));
        for i in [3, 4, 5] {
            ok(r.retire_attention(&mut slots, i));
        }
        let projection = ok(r.attention_intermediate(
            1,
            execution,
            &checked,
            Work::Project(context, 4),
            &mut slots,
            7,
            &mut crate::observability::ExecutionMeasurements::default(),
        ));
        assert_eq!(read(&r, projection), bytes(&[2., 4., 6., 8.]));
        ok(r.retire_attention(&mut slots, 6));
        let pending = ok(r.stage_attention(
            1,
            execution,
            &checked,
            Work::Residual(input, projection),
            &mut crate::observability::ExecutionMeasurements::default(),
        ));
        assert!(r.drain_attention(&mut slots, None).is_none());
        let output = ok(r.publish_attention(1, execution, pending));
        assert_eq!(read(&r, output), bytes(&[3., 5., 7., 9.]));
        assert_preserved(&r, input);
        assert_eq!(r.activation_store.resident_bytes(), 32);
    }
    #[test]
    fn each_intermediate_and_final_commit_failure_cleans_up_without_publication() {
        for successful in 0..9 {
            let (_d, mut r) = fixture(80, ReferenceFaultPlan::new());
            let input = prepare(&mut r);
            r.activation_store.fail_commit_after_for_test(successful);
            assert!(run(&mut r, input).is_err(), "commit {successful}");
            assert_eq!(r.activation_store.resident_bytes(), 16);
            assert_eq!(r.activation_store.reserved_bytes(), 0);
            assert_preserved(&r, input);
            assert_eq!(r.device_store.resident_bytes(), 288);
        }
    }
    #[test]
    fn primary_and_secondary_failures_remain_typed() {
        let (_d, mut r) = fixture(
            80,
            ReferenceFaultPlan::new()
                .fail_numerical_on_call(
                    NumericalPrimitive::SingleTokenAttention,
                    NumericalExecutionOperation::Execute,
                    1,
                )
                .fail_release_on_call(5),
        );
        let input = prepare(&mut r);
        assert!(
            matches!(run(&mut r,input),Err(RuntimeError::AttentionCleanup{primary,secondary}) if matches!(*primary,RuntimeError::AttentionBackend{source:BackendError::ReferenceNumericalFault{primitive:NumericalPrimitive::SingleTokenAttention,..},..}) && matches!(*secondary,RuntimeError::ActivationRelease{source:BackendError::ReferenceMemoryFault{operation:DeviceMemoryOperation::Release,..},..}))
        );
        assert_eq!(r.activation_store.quarantined_bytes(), 16);
        assert_eq!(r.activation_store.resident_bytes(), 16);
        assert_eq!(r.activation_store.reserved_bytes(), 0);
    }
    #[test]
    fn unsupported_architecture_is_not_executed_as_dense_attention() {
        let (_d, mut r) = fixture(80, ReferenceFaultPlan::new());
        let input = prepare(&mut r);
        r.plan = ok(ModelPlan::new(
            "unsupported",
            r.plan.tensors().cloned().collect(),
            r.plan.weight_groups().cloned().collect(),
            vec![
                Operation::new(OperationKind::Embedding, vec![WeightGroupId::new(0)]),
                Operation::with_attention(0, WeightGroupId::new(1), AttentionPlan::Unsupported),
            ],
        ));
        let before = ok(r.device_memory.probe().timeline()).len();
        assert!(matches!(
            run(&mut r, input),
            Err(RuntimeError::AttentionContract { operation: 1 })
        ));
        assert_eq!(ok(r.device_memory.probe().timeline()).len(), before);
    }
}
#[derive(Clone, Copy)]
enum Work {
    Normalize(ActivationId),
    Project(ActivationId, usize),
    Rotate(ActivationId),
    Attend(ActivationId, ActivationId, ActivationId),
    Residual(ActivationId, ActivationId),
}
pub(super) struct Pending<A: DeviceAllocation> {
    pub(super) id: ActivationId,
    pub(super) staged: StagedDeviceActivation<A>,
}
pub(super) fn contract(operation: usize) -> RuntimeError {
    RuntimeError::AttentionContract { operation }
}
pub(super) fn backend(
    operation: usize,
    phase: NumericalExecutionOperation,
    source: BackendError,
) -> RuntimeError {
    RuntimeError::AttentionBackend {
        operation,
        phase,
        source,
    }
}
fn activation_view<A: DeviceAllocation>(
    store: &DeviceActivationStore<A>,
    id: ActivationId,
    width: u64,
    device: atlas_backend::DeviceId,
    operation: usize,
) -> Result<DeviceAllocationView<'_, A>, RuntimeError> {
    let a = match store.activation(id) {
        Some(v) => v,
        None => return Err(contract(operation)),
    };
    if a.logical_dtype() != StoredDType::F32
        || a.shape() != [1, width]
        || a.device_id() != device
        || a.byte_len() != width * 4
        || a.span().length() != width * 4
    {
        return Err(contract(operation));
    }
    let span = a.span();
    let allocation = match a.allocations().get(span.allocation_index()) {
        Some(v) => v,
        None => return Err(contract(operation)),
    };
    if allocation.byte_len() != allocation.allocation().byte_len() {
        return Err(contract(operation));
    }
    let view =
        match DeviceAllocationView::new(allocation.allocation(), span.offset(), span.length()) {
            Ok(v) => v,
            Err(e) => return Err(backend(operation, NumericalExecutionOperation::Execute, e)),
        };
    if view.device_id() != device || !view.offset().is_multiple_of(4) {
        return Err(contract(operation));
    }
    Ok(view)
}
fn weight_view<A: DeviceAllocation>(
    store: &DeviceStore<A>,
    group: WeightGroupId,
    tensor: TensorId,
    operation: usize,
) -> Result<DeviceAllocationView<'_, A>, RuntimeError> {
    let group = match store.group(group) {
        Some(v) => v,
        None => return Err(contract(operation)),
    };
    let tensor = match group.tensor(tensor) {
        Some(v) => v,
        None => return Err(contract(operation)),
    };
    let span = tensor.span();
    let allocation = match group.allocations().get(span.allocation_index()) {
        Some(v) => v,
        None => return Err(contract(operation)),
    };
    match DeviceAllocationView::new(allocation.allocation(), span.offset(), span.length()) {
        Ok(v) => Ok(v),
        Err(e) => Err(backend(operation, NumericalExecutionOperation::Execute, e)),
    }
}
impl<B: DeviceMemoryBackend> Runtime<B> {
    fn validate_attention(
        &self,
        operation: usize,
        input: OperationInput,
    ) -> Result<CheckedAttention, RuntimeError> {
        let op = match self.plan.operations().get(operation) {
            Some(v) => v,
            None => {
                return Err(RuntimeError::Scheduler(
                    crate::SchedulerError::UnknownOperation {
                        operation_index: operation,
                    },
                ));
            }
        };
        let plan = match (op.kind(), op.attention()) {
            (OperationKind::Attention { .. }, Some(AttentionPlan::DensePrefix(v))) => v,
            _ => return Err(contract(operation)),
        };
        let activation = match input {
            OperationInput::Activation { activation, .. } => activation,
            _ => return Err(contract(operation)),
        };
        let rotary = match RotaryParameters::new(
            plan.heads(),
            plan.head_dimension(),
            plan.rotary_dimensions(),
            plan.rotary_base(),
            input.execution().token_position().value(),
        ) {
            Ok(v) => v,
            Err(e) => return Err(backend(operation, NumericalExecutionOperation::Execute, e)),
        };
        let mut groups = op.required_weight_groups();
        let group = match groups.next() {
            Some(v) if groups.next().is_none() && op.routed_weight_groups().is_none() => v,
            _ => return Err(contract(operation)),
        };
        let expected = match self.expected_groups.get(&group) {
            Some(v) => v,
            None => return Err(contract(operation)),
        };
        let state = match self.residency.state(group) {
            Some(v) => v,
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
        let stored = match self.device_store.group(group) {
            Some(v) => v,
            None => return Err(contract(operation)),
        };
        let device = self.device_memory.device().id();
        let mut weights = [(TensorId::new(0), StoredDType::F32); 5];
        for (i, role) in DENSE_ATTENTION_ROLES.iter().enumerate() {
            let t = match expected.tensors.iter().find(|t| t.role == *role) {
                Some(v) => v,
                None => return Err(contract(operation)),
            };
            let s = match stored.tensor(t.id) {
                Some(v) => v,
                None => return Err(contract(operation)),
            };
            if s.role() != *role
                || s.shape() != t.shape
                || s.stored_dtype() != t.stored_dtype
                || s.byte_len() != t.byte_len
                || s.device_id() != device
            {
                return Err(contract(operation));
            }
            let view = match weight_view(&self.device_store, group, t.id, operation) {
                Ok(v) => v,
                Err(e) => return Err(e),
            };
            if view.device_id() != device
                || view.length() != t.byte_len
                || !view
                    .offset()
                    .is_multiple_of(if t.stored_dtype == StoredDType::Bf16 {
                        2
                    } else {
                        4
                    })
            {
                return Err(contract(operation));
            }
            weights[i] = (t.id, t.stored_dtype);
        }
        match activation_view(
            &self.activation_store,
            activation,
            plan.hidden_size(),
            device,
            operation,
        ) {
            Ok(_) => {}
            Err(e) => return Err(e),
        }
        Ok(CheckedAttention {
            input: activation,
            group,
            plan,
            rotary,
            weights,
        })
    }
    pub(super) fn drain_attention(
        &mut self,
        slots: &mut [Option<ActivationId>],
        mut primary: Option<RuntimeError>,
    ) -> Option<RuntimeError> {
        for slot in slots {
            if let Some(id) = slot.take() {
                match self.evict_activation(id) {
                    Ok(_) => {}
                    Err(secondary) => {
                        primary = Some(match primary {
                            Some(primary) => RuntimeError::AttentionCleanup {
                                primary: Box::new(primary),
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
    pub(super) fn retire_attention(
        &mut self,
        slots: &mut [Option<ActivationId>],
        index: usize,
    ) -> Result<(), RuntimeError> {
        match slots[index].take() {
            Some(id) => match self.evict_activation(id) {
                Ok(_) => Ok(()),
                Err(e) => Err(e),
            },
            None => Ok(()),
        }
    }
    pub(super) fn discard_attention(
        &mut self,
        operation: usize,
        execution: ExecutionContext,
        pending: Pending<B::Allocation>,
        primary: RuntimeError,
    ) -> RuntimeError {
        cleanup_staged_activation(
            &mut self.activation_store,
            &mut self.device_memory,
            pending.id,
            pending.staged,
            primary,
            execution,
            operation,
        )
    }
    pub(super) fn publish_attention(
        &mut self,
        operation: usize,
        execution: ExecutionContext,
        pending: Pending<B::Allocation>,
    ) -> Result<ActivationId, RuntimeError> {
        let id = pending.id;
        match self.activation_store.commit(id, pending.staged) {
            Ok(()) => Ok(id),
            Err(failure) => {
                let (source, staged) = failure.into_parts();
                Err(self.discard_attention(
                    operation,
                    execution,
                    Pending { id, staged },
                    RuntimeError::ActivationStore {
                        activation: id,
                        source,
                    },
                ))
            }
        }
    }
}
impl<B> Runtime<B>
where
    B: LinearExecutionBackend
        + RmsNormalizationExecutionBackend
        + RotaryExecutionBackend
        + SingleTokenAttentionExecutionBackend
        + ResidualExecutionBackend
        + BlockScaledFp8LinearBackend
        + UnweightedRmsNormalizationExecutionBackend
        + TailRotaryExecutionBackend
        + SinkAttentionExecutionBackend
        + ActivationQuantizationExecutionBackend
        + KvFakeQuantizationExecutionBackend
        + Bf16RoundingExecutionBackend,
{
    pub fn execute_attention_scheduler_action(
        &mut self,
        action: SchedulerAction,
    ) -> Result<SchedulerActionOutcome, RuntimeError> {
        self.execute_attention_scheduler_action_measured(
            action,
            &mut crate::observability::ExecutionMeasurements::default(),
        )
    }

    pub(super) fn execute_attention_scheduler_action_measured(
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
                let execution = input.execution();
                let started = Instant::now();
                let result = self.execute_attention_prefix(operation_index, input, measurements);
                let result_name = if result.is_ok() {
                    "completed"
                } else {
                    "failed"
                };
                let layer = match self
                    .plan
                    .operations()
                    .get(operation_index)
                    .map(|o| o.kind())
                {
                    Some(OperationKind::Attention { layer }) => Some(*layer),
                    _ => None,
                };
                tracing::info!(
                    execution_trace_id = execution.execution_trace_id().value(),
                    token_id = execution.token_id().value(),
                    token_position = execution.token_position().value(),
                    operation_index,
                    layer = layer,
                    backend_kind = self.device_memory.device().backend().name(),
                    device_ordinal = self.device_memory.device().ordinal(),
                    elapsed_microseconds = elapsed_microseconds(started),
                    quarantined_bytes = self.activation_store.quarantined_bytes(),
                    result = result_name,
                    "attention execution finished"
                );
                result
            }
        }
    }
    fn execute_attention_prefix(
        &mut self,
        operation: usize,
        input: OperationInput,
        measurements: &mut crate::observability::ExecutionMeasurements,
    ) -> Result<SchedulerActionOutcome, RuntimeError> {
        if let Some(AttentionPlan::LatentSink(_)) = self
            .plan
            .operations()
            .get(operation)
            .and_then(|o| o.attention())
        {
            return self.execute_latent_attention(operation, input, measurements);
        }
        let checked = match self.validate_attention(operation, input) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let mut slots = [None; 8];
        let execution = input.execution();
        let result =
            self.build_attention_prefix(operation, execution, &checked, &mut slots, measurements);
        let pending = match result {
            Ok(v) => v,
            Err(primary) => {
                return Err(match self.drain_attention(&mut slots, Some(primary)) {
                    Some(e) => e,
                    None => contract(operation),
                });
            }
        };
        match self.drain_attention(&mut slots, None) {
            None => {}
            Some(primary) => {
                return Err(self.discard_attention(operation, execution, pending, primary));
            }
        }
        let id = match self.publish_attention(operation, execution, pending) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        Ok(SchedulerActionOutcome::Executed {
            operation_index: operation,
            activation: id,
            logical_dtype: StoredDType::F32,
            shape: [1, checked.plan.hidden_size()],
            byte_len: checked.plan.hidden_size() * 4,
        })
    }
    fn build_attention_prefix(
        &mut self,
        operation: usize,
        execution: ExecutionContext,
        c: &CheckedAttention,
        slots: &mut [Option<ActivationId>; 8],
        measurements: &mut crate::observability::ExecutionMeasurements,
    ) -> Result<Pending<B::Allocation>, RuntimeError> {
        // Slots are fixed and populated immediately after each atomic publication.
        // The original input never enters this ownership set.
        let norm = match self.attention_intermediate(
            operation,
            execution,
            c,
            Work::Normalize(c.input),
            slots,
            0,
            measurements,
        ) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let q = match self.attention_intermediate(
            operation,
            execution,
            c,
            Work::Project(norm, 1),
            slots,
            1,
            measurements,
        ) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let k = match self.attention_intermediate(
            operation,
            execution,
            c,
            Work::Project(norm, 2),
            slots,
            2,
            measurements,
        ) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let v = match self.attention_intermediate(
            operation,
            execution,
            c,
            Work::Project(norm, 3),
            slots,
            3,
            measurements,
        ) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        match self.retire_attention(slots, 0) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let rq = match self.attention_intermediate(
            operation,
            execution,
            c,
            Work::Rotate(q),
            slots,
            4,
            measurements,
        ) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        match self.retire_attention(slots, 1) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let rk = match self.attention_intermediate(
            operation,
            execution,
            c,
            Work::Rotate(k),
            slots,
            5,
            measurements,
        ) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        match self.retire_attention(slots, 2) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let context = match self.attention_intermediate(
            operation,
            execution,
            c,
            Work::Attend(rq, rk, v),
            slots,
            6,
            measurements,
        ) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        for index in [3, 4, 5] {
            match self.retire_attention(slots, index) {
                Ok(()) => {}
                Err(e) => return Err(e),
            }
        }
        let projection = match self.attention_intermediate(
            operation,
            execution,
            c,
            Work::Project(context, 4),
            slots,
            7,
            measurements,
        ) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        match self.retire_attention(slots, 6) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        self.stage_attention(
            operation,
            execution,
            c,
            Work::Residual(c.input, projection),
            measurements,
        )
    }
    #[allow(
        clippy::too_many_arguments,
        reason = "Explicit bounded output ownership and caller-owned numerical measurements are separate contracts"
    )]
    fn attention_intermediate(
        &mut self,
        operation: usize,
        execution: ExecutionContext,
        c: &CheckedAttention,
        work: Work,
        slots: &mut [Option<ActivationId>; 8],
        index: usize,
        measurements: &mut crate::observability::ExecutionMeasurements,
    ) -> Result<ActivationId, RuntimeError> {
        let pending = match self.stage_attention(operation, execution, c, work, measurements) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let id = match self.publish_attention(operation, execution, pending) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        slots[index] = Some(id);
        Ok(id)
    }
    fn stage_attention(
        &mut self,
        operation: usize,
        execution: ExecutionContext,
        c: &CheckedAttention,
        work: Work,
        measurements: &mut crate::observability::ExecutionMeasurements,
    ) -> Result<Pending<B::Allocation>, RuntimeError> {
        let bytes = c.plan.hidden_size() * 4;
        let id = match self.activation_store.reserve(bytes) {
            Ok(v) => v,
            Err(ActivationStoreError::CapacityExceeded { .. }) => {
                return Err(RuntimeError::InsufficientActivationCapacity {
                    required: bytes,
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
        let allocation = match self.device_memory.allocate_device_bytes(bytes) {
            Ok(v) => v,
            Err(source) => {
                return Err(cancel_activation_reservation(
                    &mut self.activation_store,
                    id,
                    RuntimeError::ActivationAllocation {
                        activation: id,
                        source,
                    },
                ));
            }
        };
        let mut staged = StagedDeviceActivation::new(
            id,
            StoredDType::F32,
            vec![1, c.plan.hidden_size()],
            bytes,
            self.device_memory.device().id(),
            DeviceActivationSpan::new(0, 0, bytes),
        );
        staged.push_allocation(allocation, bytes);
        match self.execute_attention_work(operation, c, work, &mut staged, measurements) {
            Ok(()) => Ok(Pending { id, staged }),
            Err(primary) => {
                Err(self.discard_attention(operation, execution, Pending { id, staged }, primary))
            }
        }
    }
    fn execute_attention_work(
        &mut self,
        operation: usize,
        c: &CheckedAttention,
        work: Work,
        staged: &mut StagedDeviceActivation<B::Allocation>,
        measurements: &mut crate::observability::ExecutionMeasurements,
    ) -> Result<(), RuntimeError> {
        let device = self.device_memory.device().id();
        let width = c.plan.hidden_size();
        let view = |id| activation_view(&self.activation_store, id, width, device, operation);
        let weights =
            |index: usize| weight_view(&self.device_store, c.group, c.weights[index].0, operation);
        let output = match staged.allocation_mut(0) {
            Some(v) => v,
            None => return Err(contract(operation)),
        };
        let output = match DeviceAllocationViewMut::new(output, 0, width * 4) {
            Ok(v) => v,
            Err(e) => return Err(backend(operation, NumericalExecutionOperation::Execute, e)),
        };
        let (execution_started, result) = match work {
            Work::Normalize(id) => {
                let x = match view(id) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                let w = match weights(0) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                let started = Instant::now();
                (
                    started,
                    self.device_memory.execute_rms_normalization(
                        x,
                        w,
                        width,
                        c.weights[0].1,
                        c.plan.epsilon(),
                        output,
                    ),
                )
            }
            Work::Project(id, index) => {
                let x = match view(id) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                let w = match weights(index) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                let started = Instant::now();
                (
                    started,
                    self.device_memory.execute_linear_to_f32(
                        x,
                        w,
                        width,
                        width,
                        c.weights[index].1,
                        output,
                    ),
                )
            }
            Work::Rotate(id) => {
                let x = match view(id) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                let started = Instant::now();
                (
                    started,
                    self.device_memory.execute_rotary(x, c.rotary, output),
                )
            }
            Work::Attend(q, k, v) => {
                let q = match view(q) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                let k = match view(k) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                let v = match view(v) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                let started = Instant::now();
                (
                    started,
                    self.device_memory.execute_single_token_attention(
                        q,
                        k,
                        v,
                        c.plan.heads(),
                        c.plan.head_dimension(),
                        output,
                    ),
                )
            }
            Work::Residual(l, r) => {
                let l = match view(l) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                let r = match view(r) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                let started = Instant::now();
                (
                    started,
                    self.device_memory.execute_residual_add(l, r, width, output),
                )
            }
        };
        crate::observability::add_time(
            &mut measurements.execution_nanoseconds,
            execution_started.elapsed().as_nanos(),
            &mut measurements.measurement_saturated,
        );
        match result {
            Ok(()) => {}
            Err(e) => return Err(backend(operation, NumericalExecutionOperation::Execute, e)),
        }
        let synchronization_started = Instant::now();
        let sync = match work {
            Work::Normalize(_) => self.device_memory.synchronize_rms_normalization(),
            Work::Project(..) => self.device_memory.synchronize_linear_execution(),
            Work::Rotate(_) => self.device_memory.synchronize_rotary(),
            Work::Attend(..) => self.device_memory.synchronize_attention(),
            Work::Residual(..) => self.device_memory.synchronize_residual(),
        };
        crate::observability::add_time(
            &mut measurements.synchronization_nanoseconds,
            synchronization_started.elapsed().as_nanos(),
            &mut measurements.measurement_saturated,
        );
        match sync {
            Ok(()) => Ok(()),
            Err(e) => Err(backend(
                operation,
                NumericalExecutionOperation::Synchronize,
                e,
            )),
        }
    }
}

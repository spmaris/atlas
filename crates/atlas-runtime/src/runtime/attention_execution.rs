use super::*;
use crate::KvAttentionError;
use atlas_backend::{
    ActivationQuantizationExecutionBackend, Bf16RoundingExecutionBackend,
    BlockScaledFp8LinearBackend, CompressorPoolExecutionBackend, DeviceCopyExecutionBackend,
    KvFakeQuantizationExecutionBackend, LinearExecutionBackend, NumericalExecutionOperation,
    PrefixAttentionExecutionBackend, PrefixAttentionGeometry, ResidualExecutionBackend,
    RmsNormalizationExecutionBackend, RotaryExecutionBackend, RotaryParameters,
    SingleTokenAttentionExecutionBackend, SinkAttentionExecutionBackend,
    TailRotaryExecutionBackend, UnweightedRmsNormalizationExecutionBackend,
};
use atlas_core::{AttentionPlan, DENSE_ATTENTION_ROLES, DenseAttentionPlan, ExecutionContext};
mod cached;
mod prefix;
mod work;

struct CheckedAttention {
    input: ActivationId,
    group: WeightGroupId,
    plan: DenseAttentionPlan,
    rotary: RotaryParameters,
    weights: [(TensorId, StoredDType); 5],
}

#[cfg(test)]
mod tests;
#[derive(Clone, Copy)]
enum Work {
    Normalize(ActivationId),
    Project(ActivationId, usize),
    Rotate(ActivationId),
    Attend(ActivationId, ActivationId, ActivationId),
    Residual(ActivationId, ActivationId),
    AttendPrefix(ActivationId, KvCacheId, u64),
}
pub(super) struct Pending<A: DeviceAllocation> {
    pub(super) id: ActivationId,
    pub(super) staged: StagedDeviceActivation<A>,
}
pub(super) fn contract(operation: usize) -> RuntimeError {
    RuntimeError::AttentionContract { operation }
}
pub(super) fn kv_error(error: KvAttentionError) -> RuntimeError {
    RuntimeError::KvAttention(Box::new(error))
}
pub(super) fn kv_view_error(
    operation: usize,
    cache: KvCacheId,
    source: crate::KvCacheViewError,
) -> RuntimeError {
    kv_error(KvAttentionError::View {
        operation,
        cache,
        source,
    })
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
            OperationInput::Activation { activation, .. }
            | OperationInput::ActivationWithKvCache { activation, .. } => activation,
            _ => return Err(contract(operation)),
        };
        // Without a cache the operation would ignore every earlier token.
        if let OperationInput::Activation { execution, .. } = input {
            let position = execution.token_position().value();
            if position > 0 {
                return Err(kv_error(KvAttentionError::CacheRequired {
                    operation,
                    position,
                }));
            }
        }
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
        + PrefixAttentionExecutionBackend
        + ResidualExecutionBackend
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
        + atlas_backend::OverlappedCompressorPoolExecutionBackend
        + atlas_backend::HadamardFp4ExecutionBackend
        + atlas_backend::IndexerScoreExecutionBackend
        + atlas_backend::RowGatherExecutionBackend
        + atlas_backend::ScaleExecutionBackend
        + atlas_backend::BoundedF32ReadbackBackend,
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
}

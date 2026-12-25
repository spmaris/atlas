//! Activation capacity admits one reservation at a time, so `StreamMix`
//! publishes in two steps. The coefficients activation is reserved first with
//! a second, scratch allocation holding the unnormalized mixed row `y`, because
//! `hc_pre` writes both in one call. The coefficients are committed, then the
//! site RMS reads `y` from that scratch allocation and writes the mixed row,
//! which is committed second. The scratch is accounted in, and released with,
//! the coefficients activation.

use std::time::Instant;

use atlas_backend::{
    BackendError, Bf16RoundingExecutionBackend, DeviceAllocation, DeviceAllocationView,
    DeviceAllocationViewMut, DeviceId, DeviceMemoryBackend, HyperConnectionExecutionBackend,
    HyperConnectionGeometry, NumericalExecutionOperation, RmsNormalizationExecutionBackend,
    StreamCollapseGeometry,
};
use atlas_core::{
    ActivationId, ExecutionContext, HyperConnectionPlan, OperationKind, PreMixTiming, StoredDType,
    StreamCollapsePlan, TensorId, TensorRole, WeightGroupId, WeightGroupKind,
};

use super::forward::activation_view_1d;
use super::quantization_execution::{Timing, round_bf16_in_place};
use super::wait_unless_deferred;
use super::{cancel_activation_reservation, cleanup_staged_activation};
use crate::{
    DeviceActivationSpan, DeviceActivationStore, DeviceStore, OperationInput, Runtime,
    RuntimeError, SchedulerAction, SchedulerActionOutcome, StagedDeviceActivation, TierState,
};
mod carried_mix;
mod mix_execution;
mod stream_collapse;
mod stream_combine;
mod stream_mix;

/// Whose `pre` coefficients mix the streams into a sublayer input.
#[derive(Clone, Copy)]
enum PreMix {
    /// The coefficients the operation computes itself.
    Own,
    /// Stream 0 alone: the first sublayer of a stack with a delayed mix.
    StackStart,
    /// The coefficients of the previous sublayer.
    Carried(ActivationId),
}

struct StreamWeights {
    hc_fn: TensorId,
    base: TensorId,
    scale: TensorId,
    norm: Option<(TensorId, StoredDType)>,
}

struct StreamOperation {
    plan: Option<HyperConnectionPlan>,
    collapse: Option<StreamCollapsePlan>,
    groups: Vec<WeightGroupId>,
    routed: bool,
}

struct GroupShape {
    kind: WeightGroupKind,
    matrix_rows: u64,
    flat: u64,
    scale_len: u64,
    hidden: Option<u64>,
}

fn timed(nanoseconds: &mut u128, saturated: &mut bool, started: Instant) {
    crate::observability::add_time(nanoseconds, started.elapsed().as_nanos(), saturated);
}

/// Borrows one stored weight tensor as an exactly sized, aligned view. These
/// helpers borrow single stores, not the whole runtime, so the backend can be
/// borrowed mutably while the views are alive.
fn stream_weight_view<'a, A: DeviceAllocation>(
    store: &'a DeviceStore<A>,
    device: DeviceId,
    operation: usize,
    group: WeightGroupId,
    tensor: TensorId,
    byte_len: u64,
    alignment: u64,
) -> Result<DeviceAllocationView<'a, A>, RuntimeError> {
    let contract = || RuntimeError::StreamContract { operation };
    let stored_group = match store.group(group) {
        Some(value) => value,
        None => return Err(contract()),
    };
    let stored = match stored_group.tensor(tensor) {
        Some(value) => value,
        None => return Err(contract()),
    };
    if stored.device_id() != device || stored.byte_len() != byte_len {
        return Err(contract());
    }
    let span = stored.span();
    let owned = match stored_group.allocations().get(span.allocation_index()) {
        Some(value) => value,
        None => return Err(contract()),
    };
    if owned.byte_len() != owned.allocation().byte_len() {
        return Err(contract());
    }
    let view = match DeviceAllocationView::new(owned.allocation(), span.offset(), span.length()) {
        Ok(value) => value,
        Err(source) => {
            return Err(RuntimeError::StreamBackend {
                operation,
                phase: NumericalExecutionOperation::Execute,
                source,
            });
        }
    };
    if view.device_id() != device
        || view.length() != byte_len
        || !view.offset().is_multiple_of(alignment)
    {
        return Err(contract());
    }
    Ok(view)
}

fn stream_rows_view<A: DeviceAllocation>(
    store: &DeviceActivationStore<A>,
    operation: usize,
    id: ActivationId,
    rows: u64,
    width: u64,
) -> Result<DeviceAllocationView<'_, A>, RuntimeError> {
    match store.rows_view(id) {
        Ok(view) if view.rows() == rows && view.width() == width => Ok(view.into_view()),
        _ => Err(RuntimeError::StreamContract { operation }),
    }
}

fn stream_row_view<A: DeviceAllocation>(
    store: &DeviceActivationStore<A>,
    device: DeviceId,
    operation: usize,
    id: ActivationId,
    width: u64,
) -> Result<DeviceAllocationView<'_, A>, RuntimeError> {
    match activation_view_1d(
        store,
        id,
        Some(width),
        device,
        || RuntimeError::StreamContract { operation },
        |source| RuntimeError::StreamBackend {
            operation,
            phase: NumericalExecutionOperation::Execute,
            source,
        },
    ) {
        Ok((view, _, _)) => Ok(view),
        Err(error) => Err(error),
    }
}

impl<B: DeviceMemoryBackend> Runtime<B> {
    fn stream_unknown_operation(operation: usize) -> RuntimeError {
        RuntimeError::Scheduler(crate::SchedulerError::UnknownOperation {
            operation_index: operation,
        })
    }

    fn locate_stream_weights(
        &self,
        operation: usize,
        group: WeightGroupId,
        shape: &GroupShape,
    ) -> Result<StreamWeights, RuntimeError> {
        let contract = || RuntimeError::StreamContract { operation };
        let expected = match self.weights.expected_groups.get(&group) {
            Some(value) => value,
            None => return Err(RuntimeError::UnknownWeightGroup { group }),
        };
        let members = if shape.hidden.is_some() { 4 } else { 3 };
        if expected.kind != shape.kind || expected.tensors.len() != members {
            return Err(contract());
        }
        let state = match self.weights.residency.state(group) {
            Some(value) => value,
            None => return Err(RuntimeError::UnknownWeightGroup { group }),
        };
        if state.device() != TierState::Resident {
            return Err(RuntimeError::DeviceStateNotReady {
                group,
                device: state.device(),
            });
        }
        match self.weights.device_store.validate_complete_group(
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
        let (mut hc_fn, mut base, mut scale, mut norm) = (None, None, None, None);
        for tensor in &expected.tensors {
            let slot = match (tensor.role, tensor.stored_dtype) {
                (TensorRole::Weight, StoredDType::F32)
                    if tensor.shape == [shape.matrix_rows, shape.flat] =>
                {
                    &mut hc_fn
                }
                (TensorRole::Auxiliary, StoredDType::F32)
                    if tensor.shape == [shape.matrix_rows] && base.is_none() =>
                {
                    &mut base
                }
                (TensorRole::Auxiliary, StoredDType::F32) if tensor.shape == [shape.scale_len] => {
                    &mut scale
                }
                (TensorRole::Normalization, StoredDType::F32 | StoredDType::Bf16)
                    if Some(tensor.shape.as_slice())
                        == shape.hidden.as_ref().map(std::slice::from_ref) =>
                {
                    if norm.is_some() {
                        return Err(contract());
                    }
                    norm = Some((tensor.id, tensor.stored_dtype));
                    continue;
                }
                _ => return Err(contract()),
            };
            if slot.is_some() {
                return Err(contract());
            }
            *slot = Some(tensor.id);
        }
        match (hc_fn, base, scale) {
            (Some(hc_fn), Some(base), Some(scale)) if norm.is_some() == shape.hidden.is_some() => {
                Ok(StreamWeights {
                    hc_fn,
                    base,
                    scale,
                    norm,
                })
            }
            _ => Err(contract()),
        }
    }

    fn stream_operation_plan(&self, operation: usize) -> Result<StreamOperation, RuntimeError> {
        match self.refuse_unsupported_operation(operation) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        match self.plan.operations().get(operation) {
            Some(op) => Ok(StreamOperation {
                plan: op.hyper_connection(),
                collapse: op.stream_collapse(),
                groups: op.required_weight_groups().collect(),
                routed: op.routed_weight_groups().is_some(),
            }),
            None => Err(Self::stream_unknown_operation(operation)),
        }
    }

    /// Reserves one activation covering `allocation_bytes` and allocates each
    /// buffer. Any failure releases what was allocated and cancels the
    /// reservation through the shared cleanup.
    fn stage_stream_activation(
        &mut self,
        operation: usize,
        shape: [u64; 2],
        bytes: u64,
    ) -> Result<(ActivationId, StagedDeviceActivation<B::Allocation>), RuntimeError> {
        let activation = match self.reserve_activation(operation, bytes) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let device = self.device_memory.device().id();
        let mut staged = StagedDeviceActivation::new(
            activation,
            StoredDType::F32,
            vec![shape[0], shape[1]],
            bytes,
            device,
            DeviceActivationSpan::new(0, 0, bytes),
        );
        match self.device_memory.allocate_device_bytes(bytes) {
            Ok(allocation) => {
                staged.push_allocation(allocation, bytes);
                Ok((activation, staged))
            }
            Err(source) => Err(cancel_activation_reservation(
                &mut self.activation_store,
                activation,
                RuntimeError::ActivationAllocation { activation, source },
            )),
        }
    }

    fn commit_stream_activation(
        &mut self,
        operation: usize,
        execution: ExecutionContext,
        activation: ActivationId,
        staged: StagedDeviceActivation<B::Allocation>,
    ) -> Result<(), RuntimeError> {
        match self.activation_store.commit(activation, staged) {
            Ok(()) => Ok(()),
            Err(failure) => {
                let (source, staged) = failure.into_parts();
                Err(cleanup_staged_activation(
                    &mut self.activation_store,
                    &mut self.device_memory,
                    activation,
                    staged,
                    RuntimeError::ActivationStore { activation, source },
                    execution,
                    operation,
                ))
            }
        }
    }

    fn stream_failure(
        operation: usize,
        phase: NumericalExecutionOperation,
        source: BackendError,
    ) -> RuntimeError {
        RuntimeError::StreamBackend {
            operation,
            phase,
            source,
        }
    }
}

impl<B> Runtime<B>
where
    B: HyperConnectionExecutionBackend
        + RmsNormalizationExecutionBackend
        + Bf16RoundingExecutionBackend,
{
    pub fn execute_stream_scheduler_action(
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
                let (mut exec_ns, mut sync_ns, mut saturated) = (0_u128, 0_u128, false);
                self.execute_stream_measured(
                    operation_index,
                    input,
                    &mut exec_ns,
                    &mut sync_ns,
                    &mut saturated,
                )
            }
        }
    }

    pub(crate) fn execute_stream_measured(
        &mut self,
        operation: usize,
        input: OperationInput,
        exec_ns: &mut u128,
        sync_ns: &mut u128,
        saturated: &mut bool,
    ) -> Result<SchedulerActionOutcome, RuntimeError> {
        let kind = match self.plan.operations().get(operation) {
            Some(op) => op.kind().clone(),
            None => return Err(Self::stream_unknown_operation(operation)),
        };
        match kind {
            OperationKind::StreamMix { .. } => {
                self.execute_stream_mix(operation, input, exec_ns, sync_ns, saturated)
            }
            OperationKind::StreamCombine { .. } => {
                self.execute_stream_combine(operation, input, exec_ns, sync_ns, saturated)
            }
            OperationKind::StreamCollapse => {
                self.execute_stream_collapse(operation, input, exec_ns, sync_ns, saturated)
            }
            _ => Err(RuntimeError::StreamContract { operation }),
        }
    }
}

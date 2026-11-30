//! Activation capacity admits one reservation at a time, so `StreamMix`
//! publishes in two steps. The coefficients activation is reserved first with
//! a second, scratch allocation holding the unnormalized mixed row `y`, because
//! `hc_pre` writes both in one call. The coefficients are committed, then the
//! site RMS reads `y` from that scratch allocation and writes the mixed row,
//! which is committed second. The scratch is accounted in, and released with,
//! the coefficients activation.

use std::time::Instant;

use atlas_backends::{
    BackendError, Bf16RoundingExecutionBackend, DeviceAllocation, DeviceAllocationView,
    DeviceAllocationViewMut, DeviceId, DeviceMemoryBackend, HyperConnectionExecutionBackend,
    HyperConnectionGeometry, NumericalExecutionOperation, RmsNormalizationExecutionBackend,
    StreamCollapseGeometry,
};
use atlas_core::{
    ActivationId, ExecutionContext, HyperConnectionPlan, OperationKind, StoredDType,
    StreamCollapsePlan, TensorId, TensorRole, WeightGroupId, WeightGroupKind,
};

use super::forward::activation_view_1d;
use super::quantization_execution::{Timing, round_bf16_in_place};
use super::{cancel_activation_reservation, cleanup_staged_activation};
use crate::{
    ActivationStoreError, DeviceActivationSpan, DeviceActivationStore, DeviceStore, OperationInput,
    Runtime, RuntimeError, SchedulerAction, SchedulerActionOutcome, StagedDeviceActivation,
    TierState,
};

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
        let expected = match self.expected_groups.get(&group) {
            Some(value) => value,
            None => return Err(RuntimeError::UnknownWeightGroup { group }),
        };
        let members = if shape.hidden.is_some() { 4 } else { 3 };
        if expected.kind != shape.kind || expected.tensors.len() != members {
            return Err(contract());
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
        shape: [u64; 2],
        bytes: u64,
    ) -> Result<(ActivationId, StagedDeviceActivation<B::Allocation>), RuntimeError> {
        let activation = match self.activation_store.reserve(bytes) {
            Ok(value) => value,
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

    fn execute_stream_mix(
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
        let kind = match self.plan.operations().get(operation) {
            Some(op) => op.kind().clone(),
            None => return Err(contract()),
        };
        let (layer, site) = match kind {
            OperationKind::StreamMix { layer, site } => (layer, site),
            _ => return Err(contract()),
        };
        let (rows, hidden) = (u64::from(plan.streams()), plan.hidden());
        let weights = match self.locate_stream_weights(
            operation,
            group,
            &GroupShape {
                kind: WeightGroupKind::HyperConnection { layer, site },
                matrix_rows: plan.mix_features(),
                flat: plan.stream_features(),
                scale_len: 3,
                hidden: Some(hidden),
            },
        ) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let (norm_tensor, norm_dtype) = match weights.norm {
            Some(value) => value,
            None => return Err(contract()),
        };
        let geometry = match HyperConnectionGeometry::new(
            rows,
            hidden,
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
            stream_rows_view(&self.activation_store, operation, streams_id, rows, hidden)
                .map(|_| ()),
            stream_weight_view(
                &self.device_store,
                self.device_memory.device().id(),
                operation,
                group,
                weights.hc_fn,
                geometry.weight_bytes(),
                4,
            )
            .map(|_| ()),
            stream_weight_view(
                &self.device_store,
                self.device_memory.device().id(),
                operation,
                group,
                weights.base,
                geometry.base_bytes(),
                4,
            )
            .map(|_| ()),
            stream_weight_view(
                &self.device_store,
                self.device_memory.device().id(),
                operation,
                group,
                weights.scale,
                geometry.scale_bytes(),
                4,
            )
            .map(|_| ()),
            stream_weight_view(
                &self.device_store,
                self.device_memory.device().id(),
                operation,
                group,
                norm_tensor,
                hidden
                    * if norm_dtype == StoredDType::Bf16 {
                        2
                    } else {
                        4
                    },
                if norm_dtype == StoredDType::Bf16 {
                    2
                } else {
                    4
                },
            )
            .map(|_| ()),
        ] {
            match result {
                Ok(()) => {}
                Err(error) => return Err(error),
            }
        }

        let coefficient_bytes = geometry.coefficient_bytes();
        let (coefficients, mut staged) = match self
            .stage_stream_activation([1, geometry.coefficient_features()], coefficient_bytes)
        {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let step = self.run_hyper_connection_coefficients(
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
                    coefficients,
                    staged,
                    primary,
                    execution,
                    operation,
                ));
            }
        }
        match self.commit_stream_activation(operation, execution, coefficients, staged) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }

        let y = match self.publish_hyper_connection_mix(
            operation,
            execution,
            streams_id,
            coefficients,
            geometry,
            exec_ns,
            sync_ns,
            saturated,
        ) {
            Ok(value) => value,
            Err(primary) => return Err(self.roll_back_stream_mix(&[coefficients], primary)),
        };

        let (mixed, staged) = match self.stage_site_norm(
            operation,
            execution,
            y,
            group,
            norm_tensor,
            norm_dtype,
            hidden,
            plan.site_norm_eps(),
            exec_ns,
            sync_ns,
            saturated,
        ) {
            Ok(value) => value,
            Err(primary) => return Err(self.roll_back_stream_mix(&[y, coefficients], primary)),
        };
        if let Err(retirement) = self.evict_activation(y) {
            // `y` left the store before its release failed, so only the
            // coefficients remain to roll back; the staged row is released.
            let combined = cleanup_staged_activation(
                &mut self.activation_store,
                &mut self.device_memory,
                mixed,
                staged,
                retirement,
                execution,
                operation,
            );
            return Err(self.roll_back_stream_mix(&[coefficients], combined));
        }
        match self.commit_stream_activation(operation, execution, mixed, staged) {
            Ok(()) => Ok(SchedulerActionOutcome::StreamMixed {
                operation_index: operation,
                mixed,
                coefficients,
                hidden,
                coefficient_features: geometry.coefficient_features(),
            }),
            Err(primary) => Err(self.roll_back_stream_mix(&[coefficients], primary)),
        }
    }

    fn roll_back_stream_mix(
        &mut self,
        committed: &[ActivationId],
        primary: RuntimeError,
    ) -> RuntimeError {
        let mut error = primary;
        for activation in committed {
            if let Err(secondary) = self.evict_activation(*activation) {
                error = RuntimeError::ForwardCleanup {
                    primary: Box::new(error),
                    secondary: Box::new(secondary),
                };
            }
        }
        error
    }

    /// Under a BF16 output-rounding policy, rounds `elements` F32 values of the
    /// staged output in place; a no-op otherwise. The reference returns BF16
    /// from `hc_pre`, the site norm, `hc_post` and `hc_head`.
    fn round_stream_output(
        &mut self,
        operation: usize,
        staged: &mut StagedDeviceActivation<B::Allocation>,
        elements: u64,
        exec_ns: &mut u128,
        sync_ns: &mut u128,
        saturated: &mut bool,
    ) -> Result<(), RuntimeError> {
        if !self.rounds_to_bf16() {
            return Ok(());
        }
        let allocation = match staged.allocation_mut(0) {
            Some(value) => value,
            None => return Err(RuntimeError::StreamContract { operation }),
        };
        let mut timing = Timing {
            execution: exec_ns,
            synchronization: sync_ns,
            saturated,
        };
        match round_bf16_in_place(
            &mut self.device_memory,
            allocation,
            0,
            elements,
            &mut timing,
        ) {
            Ok(()) => Ok(()),
            Err(failure) => {
                let (phase, source) = failure.into_parts();
                Err(Self::stream_failure(operation, phase, source))
            }
        }
    }

    #[allow(clippy::too_many_arguments, reason = "explicit operation context")]
    fn run_hyper_connection_coefficients(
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
        let result = self
            .device_memory
            .synchronize_hyper_connection_coefficients();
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
    fn publish_hyper_connection_mix(
        &mut self,
        operation: usize,
        execution: ExecutionContext,
        streams_id: ActivationId,
        coefficients_id: ActivationId,
        geometry: HyperConnectionGeometry,
        exec_ns: &mut u128,
        sync_ns: &mut u128,
        saturated: &mut bool,
    ) -> Result<ActivationId, RuntimeError> {
        let (y, mut staged) =
            match self.stage_stream_activation([1, geometry.hidden()], geometry.hidden_bytes()) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
        let step = self.run_hyper_connection_mix(
            operation,
            streams_id,
            coefficients_id,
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
                    y,
                    staged,
                    primary,
                    execution,
                    operation,
                ));
            }
        }
        match self.commit_stream_activation(operation, execution, y, staged) {
            Ok(()) => Ok(y),
            Err(error) => Err(error),
        }
    }

    #[allow(clippy::too_many_arguments, reason = "explicit operation context")]
    fn run_hyper_connection_mix(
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
        let result = self.device_memory.synchronize_hyper_connection_mix();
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
    fn stage_site_norm(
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
        let (mixed, mut staged) = match self.stage_stream_activation([1, hidden], hidden_bytes) {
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
                                let result = self.device_memory.synchronize_rms_normalization();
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

    fn execute_stream_combine(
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
        let result = self.device_memory.synchronize_hyper_connection_post();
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

    fn execute_stream_collapse(
        &mut self,
        operation: usize,
        input: OperationInput,
        exec_ns: &mut u128,
        sync_ns: &mut u128,
        saturated: &mut bool,
    ) -> Result<SchedulerActionOutcome, RuntimeError> {
        let contract = || RuntimeError::StreamContract { operation };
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
                &self.device_store,
                self.device_memory.device().id(),
                operation,
                group,
                weights.hc_fn,
                geometry.weight_bytes(),
                4,
            )
            .map(|_| ()),
            stream_weight_view(
                &self.device_store,
                self.device_memory.device().id(),
                operation,
                group,
                weights.base,
                geometry.base_bytes(),
                4,
            )
            .map(|_| ()),
            stream_weight_view(
                &self.device_store,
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
            match self.stage_stream_activation([1, hidden], geometry.output_bytes()) {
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
            &self.device_store,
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
            &self.device_store,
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
            &self.device_store,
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
        let result = self.device_memory.synchronize_hyper_connection_head();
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

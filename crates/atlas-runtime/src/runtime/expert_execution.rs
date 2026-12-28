use super::*;
use crate::ExpertMeasurements;
#[cfg(test)]
mod tests;

impl crate::TokenExecution {
    pub fn route_and_execute<B>(
        &mut self,
        runtime: &mut Runtime<B>,
        router_operation: usize,
        routed_operation: usize,
        input: ActivationId,
    ) -> Result<(RoutingDecision, SchedulerActionOutcome), RuntimeError>
    where
        B: ModelBackend,
    {
        self.route_and_execute_stage(
            runtime,
            (router_operation, routed_operation),
            input,
            super::routing_execution::RoutingStage::Whole,
        )
    }

    /// `route_and_execute` for a `Whole` or `Resolve` stage.
    pub(crate) fn route_and_execute_stage<B>(
        &mut self,
        runtime: &mut Runtime<B>,
        (router_operation, routed_operation): (usize, usize),
        input: ActivationId,
        stage: super::routing_execution::RoutingStage,
    ) -> Result<(RoutingDecision, SchedulerActionOutcome), RuntimeError>
    where
        B: ModelBackend,
    {
        if runtime.may_launch_early() {
            return self.route_and_launch_early(
                runtime,
                (router_operation, routed_operation),
                input,
                stage,
            );
        }
        let decision =
            match self.route_stage(runtime, (router_operation, routed_operation), input, stage) {
                Ok(v) => v,
                Err(e) => return Err(e),
            };
        self.execute_routed(runtime, routed_operation, input, decision)
    }

    /// Runs the experts of a decision whose weights are all resident.
    fn execute_routed<B>(
        &mut self,
        runtime: &mut Runtime<B>,
        routed_operation: usize,
        input: ActivationId,
        decision: RoutingDecision,
    ) -> Result<(RoutingDecision, SchedulerActionOutcome), RuntimeError>
    where
        B: ModelBackend,
    {
        let mut m = ExpertMeasurements::default();
        self.summary.expert_execution_attempted = true;
        let result = runtime.execute_expert_scheduler_action(
            SchedulerAction::ExecuteRouted {
                operation_index: routed_operation,
                input: OperationInput::Activation {
                    execution: self.summary.execution,
                    activation: input,
                },
                decision: decision.clone(),
            },
            &mut m,
        );
        self.record_experts(&m);
        match result {
            Ok(v) => Ok((decision, v)),
            Err(e) => {
                self.summary.failed = true;
                Err(e)
            }
        }
    }

    fn record_experts(&mut self, m: &ExpertMeasurements) {
        crate::observability::add_time(
            &mut self.summary.execution_nanoseconds,
            m.execution_nanoseconds,
            &mut self.summary.measurement_saturated,
        );
        crate::observability::add_time(
            &mut self.summary.synchronization_nanoseconds,
            m.synchronization_nanoseconds,
            &mut self.summary.measurement_saturated,
        );
        crate::observability::add_time(
            &mut self.summary.barrier_nanoseconds,
            m.barrier_nanoseconds,
            &mut self.summary.measurement_saturated,
        );
        crate::observability::add(
            &mut self.summary.executed_expert_count,
            m.executed_experts,
            &mut self.summary.measurement_saturated,
        );
        self.summary.measurement_saturated |= m.measurement_saturated;
        self.cleanup(m.cleanup);
        self.quarantine(m.quarantined_bytes);
    }
}
use super::quantization_execution::{
    Timing, quantize_activation, quantize_activation_unsynchronized, round_bf16_in_place,
    round_bf16_unsynchronized,
};
use atlas_backend::DeviceId;
use atlas_backend::ModelBackend;
use atlas_backend::{BlockScaledFp8Geometry, NumericalExecutionOperation as Phase};
use atlas_core::{
    ExecutionContext, ExpertPlan, ExpertSelection, RoutingDecision, RoutingWeightPlacement,
    RoutingWeightSource,
};
mod contribution;
mod early_launch;
#[cfg(test)]
pub(in crate::runtime) use early_launch::early_launch_bytes;
mod expert_work;
mod grouped;
mod grouped_buffers;
mod grouped_launches;
mod grouped_projection;
mod grouped_slice;
mod scheduler_action;
mod validation;
pub(super) use self::grouped::GroupedRow;

/// Ownership slots of one expert contribution: gate, up, SiLU, product, weighted product,
/// the accumulator, and the quantized input of a quantized-input policy.
const EXPERT_SLOTS: usize = 7;
const QUANTIZED_SLOT: usize = 6;

struct Pending<A: DeviceAllocation> {
    id: ActivationId,
    staged: StagedDeviceActivation<A>,
}
#[derive(Clone, Copy)]
enum Work {
    Quantize(ActivationId, u64, u64),
    Project {
        group: WeightGroupId,
        role: TensorRole,
        input: ActivationId,
        columns: u64,
        rows: u64,
        quantized: bool,
    },
    GatedProduct(ActivationId, ActivationId, u64, f32, Option<f32>),
    Scale(ActivationId, u64, f32),
    Add(ActivationId, ActivationId, u64),
}
impl Work {
    fn width(self) -> u64 {
        match self {
            Self::Quantize(_, columns, block) => columns + columns / block,
            Self::Project { rows, .. } => rows,
            Self::GatedProduct(_, _, n, _, _) | Self::Scale(_, n, _) | Self::Add(_, _, n) => n,
        }
    }
}
fn contract(operation: usize) -> RuntimeError {
    RuntimeError::ExpertContract { operation }
}
fn backend(operation: usize, phase: Phase, source: BackendError) -> RuntimeError {
    RuntimeError::ExpertBackend {
        operation,
        phase,
        source,
    }
}
fn view<A: DeviceAllocation>(
    store: &DeviceActivationStore<A>,
    id: ActivationId,
    width: u64,
    device: DeviceId,
    operation: usize,
) -> Result<DeviceAllocationView<'_, A>, RuntimeError> {
    let a = match store.activation(id) {
        Some(v) => v,
        None => return Err(contract(operation)),
    };
    let bytes = match width.checked_mul(4) {
        Some(v) => v,
        None => return Err(contract(operation)),
    };
    if a.logical_dtype() != StoredDType::F32
        || a.shape() != [1, width]
        || a.device_id() != device
        || a.byte_len() != bytes
        || a.span().length() != bytes
    {
        return Err(contract(operation));
    }
    let s = a.span();
    let allocation = match a.allocations().get(s.allocation_index()) {
        Some(v) => v,
        None => return Err(contract(operation)),
    };
    if allocation.byte_len() != allocation.allocation().byte_len() {
        return Err(contract(operation));
    }
    match DeviceAllocationView::new(allocation.allocation(), s.offset(), s.length()) {
        Ok(v) if v.device_id() == device && v.offset().is_multiple_of(4) => Ok(v),
        Ok(_) => Err(contract(operation)),
        Err(e) => Err(backend(operation, Phase::Execute, e)),
    }
}
fn quantized_views<A: DeviceAllocation>(
    store: &DeviceActivationStore<A>,
    id: ActivationId,
    columns: u64,
    block: u64,
    device: DeviceId,
    operation: usize,
) -> Result<(DeviceAllocationView<'_, A>, DeviceAllocationView<'_, A>), RuntimeError> {
    if block == 0 || columns == 0 || !columns.is_multiple_of(block) {
        return Err(contract(operation));
    }
    let blocks = columns / block;
    let width = columns + blocks;
    let a = match store.activation(id) {
        Some(v) => v,
        None => return Err(contract(operation)),
    };
    let bytes = match width.checked_mul(4) {
        Some(v) => v,
        None => return Err(contract(operation)),
    };
    if a.logical_dtype() != StoredDType::F32
        || a.shape() != [1, width]
        || a.device_id() != device
        || a.byte_len() != bytes
        || a.span().length() != bytes
    {
        return Err(contract(operation));
    }
    let s = a.span();
    let allocation = match a.allocations().get(s.allocation_index()) {
        Some(v) => v,
        None => return Err(contract(operation)),
    };
    if allocation.byte_len() != allocation.allocation().byte_len() || !s.offset().is_multiple_of(4)
    {
        return Err(contract(operation));
    }
    let values = match DeviceAllocationView::new(allocation.allocation(), s.offset(), columns * 4) {
        Ok(v) if v.device_id() == device => v,
        Ok(_) => return Err(contract(operation)),
        Err(e) => return Err(backend(operation, Phase::Execute, e)),
    };
    let scales = match DeviceAllocationView::new(
        allocation.allocation(),
        s.offset() + columns * 4,
        blocks * 4,
    ) {
        Ok(v) if v.device_id() == device => v,
        Ok(_) => return Err(contract(operation)),
        Err(e) => return Err(backend(operation, Phase::Execute, e)),
    };
    Ok((values, scales))
}
fn weight<A: DeviceAllocation>(
    store: &DeviceStore<A>,
    group: WeightGroupId,
    tensor: TensorId,
    operation: usize,
) -> Result<DeviceAllocationView<'_, A>, RuntimeError> {
    let g = match store.group(group) {
        Some(v) => v,
        None => return Err(contract(operation)),
    };
    let t = match g.tensor(tensor) {
        Some(v) => v,
        None => return Err(contract(operation)),
    };
    let s = t.span();
    let a = match g.allocations().get(s.allocation_index()) {
        Some(v) => v,
        None => return Err(contract(operation)),
    };
    if a.byte_len() != a.allocation().byte_len() {
        return Err(contract(operation));
    }
    match DeviceAllocationView::new(a.allocation(), s.offset(), s.length()) {
        Ok(v) => Ok(v),
        Err(e) => Err(backend(operation, Phase::Execute, e)),
    }
}
impl<B: DeviceMemoryBackend> Runtime<B> {
    fn emit_expert_terminal(
        &self,
        operation_index: usize,
        execution: ExecutionContext,
        m: &ExpertMeasurements,
        success: bool,
    ) {
        let layer = match self
            .plan
            .operations()
            .get(operation_index)
            .map(|o| o.kind())
        {
            Some(OperationKind::SparseExperts { layer }) => Some(*layer),
            _ => None,
        };
        let scope = match self
            .plan
            .operations()
            .get(operation_index)
            .and_then(|o| o.expert_execution())
            .and_then(|p| p.shared_group())
        {
            Some(_) => "selected_and_shared_experts",
            None => "selected_experts",
        };
        tracing::info!(execution_trace_id=execution.execution_trace_id().value(),token_id=execution.token_id().value(),token_position=execution.token_position().value(),operation_index,layer,backend_kind=self.device_memory.device().backend().name(),device_ordinal=self.device_memory.device().ordinal(),result=if success{"completed"}else{"failed"},expert_execution=true,scope=scope,execution_nanoseconds=m.execution_nanoseconds,synchronization_nanoseconds=m.synchronization_nanoseconds,barrier_nanoseconds=m.barrier_nanoseconds,quarantined_bytes=m.quarantined_bytes,cleanup=?m.cleanup,"selected expert operation finished");
    }
    fn drain_experts(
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
                            Some(primary) => RuntimeError::ExpertCleanup {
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
    fn retire_expert(
        &mut self,
        slots: &mut [Option<ActivationId>; EXPERT_SLOTS],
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
}
fn routing_weight(p: ExpertPlan, s: ExpertSelection) -> Option<f32> {
    let value = match p.weight_source() {
        RoutingWeightSource::Unit => 1.,
        RoutingWeightSource::RawScore => s.raw_score(),
        RoutingWeightSource::Normalized => match s.normalized_weight() {
            Some(v) => v,
            None => return None,
        },
    };
    if value.is_finite() && (p.weight_source() != RoutingWeightSource::Normalized || value >= 0.) {
        Some(value)
    } else {
        None
    }
}

#[cfg(test)]
mod grouped_tests;

#[cfg(test)]
mod grouped_failure_tests;

#[cfg(test)]
mod grouped_buffers_tests;

#[cfg(test)]
mod grouped_piece_tests;

#[cfg(all(test, feature = "rocm"))]
mod grouped_launched_rocm_tests;

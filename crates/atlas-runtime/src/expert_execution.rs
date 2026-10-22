use super::*;
use crate::ExpertMeasurements;
#[cfg(test)]
mod tests {
    use super::*;
    use crate::*;
    use atlas_backends::*;
    use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
    use atlas_core::*;
    mod fixtures {
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/support/expert.rs"
        ));
    }
    use fixtures::*;
    #[test]
    fn raw_normalized_and_unit_weights_have_distinct_literal_effects() {
        for (source, normalized, expected) in [
            (RoutingWeightSource::Unit, None, 1.4621172),
            (RoutingWeightSource::RawScore, None, -2.9242344),
            (RoutingWeightSource::Normalized, Some(0.25), 0.3655293),
        ] {
            for placement in [
                RoutingWeightPlacement::BeforeDown,
                RoutingWeightPlacement::AfterDown,
            ] {
                let (_d, mut r, input, _) = fixture(80, ReferenceFaultPlan::new());
                let p = ok(ExpertPlan::new(2, 3, 0., source, placement));
                r.plan = ok(ModelPlan::new(
                    "expert",
                    r.plan.tensors().cloned().collect(),
                    r.plan.weight_groups().cloned().collect(),
                    vec![
                        r.plan.operations()[0].clone(),
                        Operation::with_routed_weights(
                            OperationKind::SparseExperts { layer: 0 },
                            vec![],
                            vec![
                                WeightGroupId::new(1),
                                WeightGroupId::new(2),
                                WeightGroupId::new(3),
                            ],
                            2,
                        )
                        .with_expert_execution(p),
                    ],
                ));
                let decision = RoutingDecision::new(vec![ExpertSelection::new(
                    WeightGroupId::new(1),
                    0,
                    -2.,
                    normalized,
                )]);
                let output = match ok(run(&mut r, input, decision)) {
                    SchedulerActionOutcome::Executed { activation, .. } => activation,
                    _ => panic!("output"),
                };
                assert_eq!(read(&r, output), bytes(&[expected, expected * 2.]));
            }
        }
    }
    #[test]
    fn invalid_selected_metadata_refuses_before_backend_work() {
        for field in 0..4 {
            let (_d, mut r, input, decision) = fixture(80, ReferenceFaultPlan::new());
            let expected = r
                .expected_groups
                .get_mut(&WeightGroupId::new(1))
                .expect("group");
            match field {
                0 => expected.tensors[0].role = TensorRole::Auxiliary,
                1 => expected.tensors[0].stored_dtype = StoredDType::U8,
                2 => expected.tensors[0].shape = vec![2, 3],
                _ => expected.tensors[0].byte_len = 20,
            };
            let before = ok(r.device_memory.probe().timeline()).len();
            assert!(run(&mut r, input, decision).is_err());
            assert_eq!(ok(r.device_memory.probe().timeline()).len(), before);
            assert_eq!(r.activation_store.resident_bytes(), 8);
        }
    }
    #[test]
    fn all_intermediate_and_final_commit_failures_preserve_input_and_publish_no_output() {
        for successful in 0..14 {
            let (_d, mut r, input, decision) = fixture(80, ReferenceFaultPlan::new());
            r.activation_store.fail_commit_after_for_test(successful);
            assert!(run(&mut r, input, decision).is_err(), "commit {successful}");
            assert_eq!(r.activation_store.resident_bytes(), 8);
            assert_eq!(r.activation_store.reserved_bytes(), 0);
            assert_eq!(read(&r, input), bytes(&[1., 2.]));
        }
    }
    #[test]
    fn primary_execution_error_and_secondary_cleanup_error_survive_quarantine() {
        let (_d, mut r, input, decision) = fixture(
            80,
            ReferenceFaultPlan::new()
                .fail_execute_linear_on_call(1)
                .fail_release_on_call(1),
        );
        let error = run(&mut r, input, decision).expect_err("primary and cleanup");
        assert!(matches!(error, RuntimeError::ActivationCleanup { .. }));
        assert_eq!(r.activation_store.quarantined_bytes(), 12);
        assert_eq!(read(&r, input), bytes(&[1., 2.]));
        assert_eq!(r.device_store.resident_bytes(), 152);
    }
}

impl crate::TokenExecution {
    pub fn route_and_execute<B>(
        &mut self,
        runtime: &mut Runtime<B>,
        router_operation: usize,
        routed_operation: usize,
        input: ActivationId,
    ) -> Result<(RoutingDecision, SchedulerActionOutcome), RuntimeError>
    where
        B: LinearExecutionBackend
            + atlas_backends::RouterScoreReadbackBackend
            + SiluExecutionBackend
            + MultiplyExecutionBackend
            + ScaleExecutionBackend
            + ResidualExecutionBackend,
        B: atlas_backends::PackedF4ExecutionBackend,
    {
        let decision =
            match self.route_and_prepare(runtime, router_operation, routed_operation, input) {
                Ok(v) => v,
                Err(e) => return Err(e),
            };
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
        crate::observability::add(
            &mut self.summary.executed_expert_count,
            m.executed_experts,
            &mut self.summary.measurement_saturated,
        );
        self.summary.measurement_saturated |= m.measurement_saturated;
        self.cleanup(m.cleanup);
        self.quarantine(m.quarantined_bytes);
        match result {
            Ok(v) => Ok((decision, v)),
            Err(e) => {
                self.summary.failed = true;
                Err(e)
            }
        }
    }
}
use atlas_backends::DeviceId;
use atlas_backends::{
    LinearExecutionBackend, MultiplyExecutionBackend, NumericalExecutionOperation as Phase,
    ResidualExecutionBackend, ScaleExecutionBackend, SiluExecutionBackend,
};
use atlas_core::{
    ExecutionContext, ExpertPlan, ExpertSelection, RoutingDecision, RoutingWeightPlacement,
    RoutingWeightSource,
};

struct Pending<A: DeviceAllocation> {
    id: ActivationId,
    staged: StagedDeviceActivation<A>,
}
#[derive(Clone, Copy)]
enum Work {
    Project {
        group: WeightGroupId,
        role: TensorRole,
        input: ActivationId,
        columns: u64,
        rows: u64,
    },
    Silu(ActivationId, u64, f32),
    Multiply(ActivationId, ActivationId, u64, f32),
    Scale(ActivationId, u64, f32),
    Add(ActivationId, ActivationId, u64),
}
impl Work {
    fn width(self) -> u64 {
        match self {
            Self::Project { rows, .. } => rows,
            Self::Silu(_, n, _)
            | Self::Multiply(_, _, n, _)
            | Self::Scale(_, n, _)
            | Self::Add(_, _, n) => n,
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
        atlas_utils::info!(execution_trace_id=execution.execution_trace_id().value(),token_id=execution.token_id().value(),token_position=execution.token_position().value(),operation_index,layer,backend_kind=self.device_memory.device().backend().name(),device_ordinal=self.device_memory.device().ordinal(),result=if success{"completed"}else{"failed"},expert_execution=true,scope="selected_experts",execution_nanoseconds=m.execution_nanoseconds,synchronization_nanoseconds=m.synchronization_nanoseconds,quarantined_bytes=m.quarantined_bytes,cleanup=?m.cleanup,"selected expert operation finished");
    }
    fn validate_expert_input(
        &self,
        operation: usize,
        input: OperationInput,
        decision: &RoutingDecision,
    ) -> Result<(ExpertPlan, u32, ActivationId), RuntimeError> {
        let op = match self.plan.operations().get(operation) {
            Some(v) => v,
            None => return Err(contract(operation)),
        };
        let layer = match op.kind() {
            OperationKind::SparseExperts { layer } => *layer,
            _ => return Err(contract(operation)),
        };
        let p = match op.expert_execution() {
            Some(v) => v,
            None => return Err(contract(operation)),
        };
        let routed = match op.routed_weight_groups() {
            Some(v) => v,
            None => return Err(contract(operation)),
        };
        let execution = input.execution();
        let input = match input {
            OperationInput::Activation { activation, .. } => activation,
            _ => return Err(contract(operation)),
        };
        if decision.selections().len() == 0 || decision.selections().len() > routed.max_active() {
            return Err(contract(operation));
        }
        match self.next_actions(
            operation,
            Some(OperationInput::Activation {
                activation: input,
                execution,
            }),
            Some(decision),
        ) {
            Ok(_) => {}
            Err(e) => return Err(e),
        }
        for (rank, s) in decision.selections().enumerate() {
            if s.rank() != rank
                || !s.raw_score().is_finite()
                || !routed.candidates().any(|g| g == s.group())
                || decision
                    .selections()
                    .take(rank)
                    .any(|other| other.group() == s.group())
            {
                return Err(contract(operation));
            }
            match routing_weight(p, s) {
                Some(_) => {}
                None => return Err(contract(operation)),
            };
            let group = s.group();
            let expected = match self.expected_groups.get(&group) {
                Some(v) => v,
                None => return Err(contract(operation)),
            };
            let state = match self.residency.state(group) {
                Some(v) => v,
                None => return Err(contract(operation)),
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
            };
            let stored = match self.device_store.group(group) {
                Some(v) => v,
                None => return Err(contract(operation)),
            };
            for t in &expected.tensors {
                let spec = match self.plan.tensor(t.id) {
                    Some(v) => v,
                    None => return Err(contract(operation)),
                };
                let a = match stored.tensor(t.id) {
                    Some(v) => v,
                    None => return Err(contract(operation)),
                };
                if a.role() != t.role
                    || a.shape() != t.shape
                    || a.stored_dtype() != t.stored_dtype
                    || a.byte_len() != t.byte_len
                    || a.device_id() != self.device_memory.device().id()
                {
                    return Err(contract(operation));
                }
                if matches!(
                    t.role,
                    TensorRole::ExpertGateWeight
                        | TensorRole::ExpertUpWeight
                        | TensorRole::ExpertDownWeight
                ) {
                    match p.validate_projection(t.role, spec) {
                        Ok(()) => {}
                        Err(_) => return Err(contract(operation)),
                    };
                }
                let v = match weight(&self.device_store, group, t.id, operation) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                let align = match t.stored_dtype {
                    StoredDType::F32 => 4,
                    StoredDType::Bf16 => 2,
                    _ => 1,
                };
                if v.device_id() != self.device_memory.device().id()
                    || v.length() != t.byte_len
                    || !v.offset().is_multiple_of(align)
                {
                    return Err(contract(operation));
                }
            }
        }
        match view(
            &self.activation_store,
            input,
            p.hidden_size(),
            self.device_memory.device().id(),
            operation,
        ) {
            Ok(_) => Ok((p, layer, input)),
            Err(e) => Err(e),
        }
    }
    fn drain_experts(
        &mut self,
        slots: &mut [Option<ActivationId>; 6],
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
        slots: &mut [Option<ActivationId>; 6],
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
impl<B> Runtime<B>
where
    B: LinearExecutionBackend
        + SiluExecutionBackend
        + MultiplyExecutionBackend
        + ScaleExecutionBackend
        + ResidualExecutionBackend,
    B: atlas_backends::PackedF4ExecutionBackend,
{
    pub fn execute_expert_scheduler_action(
        &mut self,
        action: SchedulerAction,
        m: &mut ExpertMeasurements,
    ) -> Result<SchedulerActionOutcome, RuntimeError> {
        match action {
            SchedulerAction::ExecuteRouted {
                operation_index,
                input,
                decision,
            } => {
                let before = self.activation_store.quarantined_bytes();
                let mut slots = [None; 6];
                let execution = input.execution();
                let checked = self.validate_expert_input(operation_index, input, &decision);
                let (p, layer, activation) = match checked {
                    Ok(v) => v,
                    Err(e) => {
                        self.emit_expert_terminal(operation_index, execution, m, false);
                        return Err(e);
                    }
                };
                let result = self.build_experts(
                    operation_index,
                    execution,
                    p,
                    layer,
                    activation,
                    &decision,
                    &mut slots,
                    m,
                );
                let result = match result {
                    Err(primary) => Err(match self.drain_experts(&mut slots, Some(primary)) {
                        Some(e) => e,
                        None => contract(operation_index),
                    }),
                    Ok(pending) => match self.drain_experts(&mut slots, None) {
                        Some(primary) => Err(cleanup_staged_activation(
                            &mut self.activation_store,
                            &mut self.device_memory,
                            pending.id,
                            pending.staged,
                            primary,
                            execution,
                            operation_index,
                        )),
                        None => match self.publish_expert(operation_index, execution, pending) {
                            Ok(activation) => Ok(SchedulerActionOutcome::Executed {
                                operation_index,
                                activation,
                                logical_dtype: StoredDType::F32,
                                shape: [1, p.hidden_size()],
                                byte_len: p.hidden_size() * 4,
                            }),
                            Err(e) => Err(e),
                        },
                    },
                };
                m.quarantined_bytes = self
                    .activation_store
                    .quarantined_bytes()
                    .saturating_sub(before);
                m.cleanup = if m.quarantined_bytes > 0 {
                    crate::CleanupStatus::Quarantined
                } else if result.as_ref().err().is_some_and(|e| {
                    matches!(
                        e,
                        RuntimeError::ExpertCleanup { .. }
                            | RuntimeError::ActivationCleanup { .. }
                            | RuntimeError::ActivationRelease { .. }
                    )
                }) {
                    crate::CleanupStatus::Failed
                } else if m.allocated_outputs > 0 {
                    crate::CleanupStatus::Released
                } else {
                    crate::CleanupStatus::NotNeeded
                };
                self.emit_expert_terminal(operation_index, execution, m, result.is_ok());
                result
            }
            action => self.execute_scheduler_action(action),
        }
    }
    #[allow(
        clippy::too_many_arguments,
        reason = "explicit operation context and bounded temporary ownership"
    )]
    fn build_experts(
        &mut self,
        op: usize,
        e: ExecutionContext,
        p: ExpertPlan,
        layer: u32,
        input: ActivationId,
        decision: &RoutingDecision,
        slots: &mut [Option<ActivationId>; 6],
        m: &mut ExpertMeasurements,
    ) -> Result<Pending<B::Allocation>, RuntimeError> {
        for selection in decision.selections() {
            let before_exec = m.execution_nanoseconds;
            let before_sync = m.synchronization_nanoseconds;
            let result = self.build_contribution(op, e, p, input, selection, slots, m);
            atlas_utils::info!(
                execution_trace_id = e.execution_trace_id().value(),
                token_id = e.token_id().value(),
                token_position = e.token_position().value(),
                operation_index = op,
                layer,
                group_id = selection.group().value(),
                selection_rank = selection.rank(),
                raw_router_score = f64::from(selection.raw_score()),
                normalized_routing_weight = selection.normalized_weight().map(f64::from),
                backend_kind = self.device_memory.device().backend().name(),
                device_ordinal = self.device_memory.device().ordinal(),
                execution_nanoseconds = m.execution_nanoseconds.saturating_sub(before_exec),
                synchronization_nanoseconds =
                    m.synchronization_nanoseconds.saturating_sub(before_sync),
                result = if result.is_ok() {
                    "contribution_ready"
                } else {
                    "failed"
                },
                execution_source = "device_resident",
                expert_execution = true,
                "expert execution finished"
            );
            let contribution = match result {
                Ok(v) => v,
                Err(e) => return Err(e),
            };
            crate::observability::add(&mut m.executed_experts, 1, &mut m.measurement_saturated);
            match slots[5] {
                None => {
                    slots[0] = None;
                    slots[5] = Some(contribution);
                }
                Some(acc) => {
                    let next = match self.expert_intermediate(
                        op,
                        e,
                        Work::Add(acc, contribution, p.hidden_size()),
                        slots,
                        1,
                        m,
                    ) {
                        Ok(v) => v,
                        Err(e) => return Err(e),
                    };
                    for index in [0, 5] {
                        match self.retire_expert(slots, index) {
                            Ok(()) => {}
                            Err(e) => return Err(e),
                        }
                    }
                    slots[1] = None;
                    slots[5] = Some(next);
                }
            }
        }
        let acc = match slots[5] {
            Some(v) => v,
            None => return Err(contract(op)),
        };
        // One explicit final staging copy avoids exposing the final output if a
        // later temporary release fails. No activation pooling is involved.
        self.stage_expert(op, e, Work::Scale(acc, p.hidden_size(), 1.), m)
    }
    #[allow(
        clippy::too_many_arguments,
        reason = "explicit checked plan, execution context, selection and temporary ownership"
    )]
    fn build_contribution(
        &mut self,
        op: usize,
        e: ExecutionContext,
        p: ExpertPlan,
        input: ActivationId,
        s: ExpertSelection,
        slots: &mut [Option<ActivationId>; 6],
        m: &mut ExpertMeasurements,
    ) -> Result<ActivationId, RuntimeError> {
        let h = p.hidden_size();
        let n = p.intermediate_size();
        let group = s.group();
        let work = [
            Work::Project {
                group,
                role: TensorRole::ExpertGateWeight,
                input,
                columns: h,
                rows: n,
            },
            Work::Project {
                group,
                role: TensorRole::ExpertUpWeight,
                input,
                columns: h,
                rows: n,
            },
        ];
        for (i, w) in work.into_iter().enumerate() {
            match self.expert_intermediate(op, e, w, slots, i, m) {
                Ok(_) => {}
                Err(e) => return Err(e),
            }
        }
        let gate = match slots[0] {
            Some(v) => v,
            None => return Err(contract(op)),
        };
        let up = match slots[1] {
            Some(v) => v,
            None => return Err(contract(op)),
        };
        let silu = match self.expert_intermediate(
            op,
            e,
            Work::Silu(gate, n, p.clamp_limit()),
            slots,
            2,
            m,
        ) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        match self.retire_expert(slots, 0) {
            Ok(()) => {}
            Err(e) => return Err(e),
        };
        let product = match self.expert_intermediate(
            op,
            e,
            Work::Multiply(silu, up, n, p.clamp_limit()),
            slots,
            3,
            m,
        ) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        for i in [1, 2] {
            match self.retire_expert(slots, i) {
                Ok(()) => {}
                Err(e) => return Err(e),
            }
        }
        let scale = match routing_weight(p, s) {
            Some(v) => v,
            None => return Err(contract(op)),
        };
        let first = match p.weight_placement() {
            RoutingWeightPlacement::BeforeDown => Work::Scale(product, n, scale),
            RoutingWeightPlacement::AfterDown => Work::Project {
                group,
                role: TensorRole::ExpertDownWeight,
                input: product,
                columns: n,
                rows: h,
            },
        };
        let mid = match self.expert_intermediate(op, e, first, slots, 4, m) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        match self.retire_expert(slots, 3) {
            Ok(()) => {}
            Err(e) => return Err(e),
        };
        let last = match p.weight_placement() {
            RoutingWeightPlacement::BeforeDown => Work::Project {
                group,
                role: TensorRole::ExpertDownWeight,
                input: mid,
                columns: n,
                rows: h,
            },
            RoutingWeightPlacement::AfterDown => Work::Scale(mid, h, scale),
        };
        let result = match self.expert_intermediate(op, e, last, slots, 0, m) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        match self.retire_expert(slots, 4) {
            Ok(()) => Ok(result),
            Err(e) => Err(e),
        }
    }
    fn expert_intermediate(
        &mut self,
        op: usize,
        e: ExecutionContext,
        work: Work,
        slots: &mut [Option<ActivationId>; 6],
        index: usize,
        m: &mut ExpertMeasurements,
    ) -> Result<ActivationId, RuntimeError> {
        let pending = match self.stage_expert(op, e, work, m) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let id = match self.publish_expert(op, e, pending) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        slots[index] = Some(id);
        Ok(id)
    }
    fn publish_expert(
        &mut self,
        op: usize,
        e: ExecutionContext,
        pending: Pending<B::Allocation>,
    ) -> Result<ActivationId, RuntimeError> {
        let id = pending.id;
        match self.activation_store.commit(id, pending.staged) {
            Ok(()) => Ok(id),
            Err(failure) => {
                let (source, staged) = failure.into_parts();
                Err(cleanup_staged_activation(
                    &mut self.activation_store,
                    &mut self.device_memory,
                    id,
                    staged,
                    RuntimeError::ActivationStore {
                        activation: id,
                        source,
                    },
                    e,
                    op,
                ))
            }
        }
    }
    fn stage_expert(
        &mut self,
        op: usize,
        e: ExecutionContext,
        work: Work,
        m: &mut ExpertMeasurements,
    ) -> Result<Pending<B::Allocation>, RuntimeError> {
        let width = work.width();
        let bytes = match width.checked_mul(4) {
            Some(v) => v,
            None => return Err(contract(op)),
        };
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
            vec![1, width],
            bytes,
            self.device_memory.device().id(),
            DeviceActivationSpan::new(0, 0, bytes),
        );
        crate::observability::add(&mut m.allocated_outputs, 1, &mut m.measurement_saturated);
        staged.push_allocation(allocation, bytes);
        match self.execute_expert_work(op, work, &mut staged, m) {
            Ok(()) => Ok(Pending { id, staged }),
            Err(primary) => Err(cleanup_staged_activation(
                &mut self.activation_store,
                &mut self.device_memory,
                id,
                staged,
                primary,
                e,
                op,
            )),
        }
    }
    fn execute_expert_work(
        &mut self,
        op: usize,
        work: Work,
        staged: &mut StagedDeviceActivation<B::Allocation>,
        m: &mut ExpertMeasurements,
    ) -> Result<(), RuntimeError> {
        let device = self.device_memory.device().id();
        let av = |id, n| view(&self.activation_store, id, n, device, op);
        let allocation = match staged.allocation_mut(0) {
            Some(v) => v,
            None => return Err(contract(op)),
        };
        let output = match DeviceAllocationViewMut::new(allocation, 0, work.width() * 4) {
            Ok(v) => v,
            Err(err) => return Err(backend(op, Phase::Execute, err)),
        };
        let start = Instant::now();
        let mut packed_projection = false;
        let result = match work {
            Work::Project {
                group,
                role,
                input,
                columns,
                rows,
            } => {
                let g = match self.plan.weight_group(group) {
                    Some(v) => v,
                    None => return Err(contract(op)),
                };
                let id = match g.members().find(|m| m.role() == role) {
                    Some(v) => v.tensor(),
                    None => return Err(contract(op)),
                };
                let spec = match self.plan.tensor(id) {
                    Some(v) => v,
                    None => return Err(contract(op)),
                };
                let x = match av(input, columns) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                let w = match weight(&self.device_store, group, id, op) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                if spec.packed_layout().is_some() {
                    packed_projection = true;
                    let scale_id = match spec.quantization().and_then(|q| q.scale()) {
                        Some(v) => v,
                        None => return Err(contract(op)),
                    };
                    let scales = match weight(&self.device_store, group, scale_id, op) {
                        Ok(v) => v,
                        Err(e) => return Err(e),
                    };
                    let geometry = match atlas_backends::PackedF4Geometry::new(columns, rows) {
                        Ok(v) => v,
                        Err(e) => return Err(backend(op, Phase::Execute, e)),
                    };
                    self.device_memory
                        .execute_packed_f4_to_f32(x, w, scales, geometry, output)
                } else {
                    self.device_memory.execute_linear_to_f32(
                        x,
                        w,
                        columns,
                        rows,
                        spec.stored_dtype(),
                        output,
                    )
                }
            }
            Work::Silu(id, n, limit) => {
                let x = match av(id, n) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                self.device_memory.execute_silu(x, n, limit, output)
            }
            Work::Multiply(l, r, n, limit) => {
                let l = match av(l, n) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                let r = match av(r, n) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                self.device_memory.execute_multiply(l, r, n, limit, output)
            }
            Work::Scale(id, n, scale) => {
                let x = match av(id, n) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                self.device_memory.execute_scale(x, n, scale, output)
            }
            Work::Add(l, r, n) => {
                let l = match av(l, n) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                let r = match av(r, n) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                self.device_memory.execute_residual_add(l, r, n, output)
            }
        };
        crate::observability::add_time(
            &mut m.execution_nanoseconds,
            start.elapsed().as_nanos(),
            &mut m.measurement_saturated,
        );
        match result {
            Ok(()) => {}
            Err(err) => return Err(backend(op, Phase::Execute, err)),
        };
        let start = Instant::now();
        let sync = match work {
            Work::Project { .. } => {
                if packed_projection {
                    self.device_memory.synchronize_packed_f4()
                } else {
                    self.device_memory.synchronize_linear_execution()
                }
            }
            Work::Silu(..) => self.device_memory.synchronize_silu(),
            Work::Multiply(..) => self.device_memory.synchronize_multiply(),
            Work::Scale(..) => self.device_memory.synchronize_scale(),
            Work::Add(..) => self.device_memory.synchronize_residual(),
        };
        crate::observability::add_time(
            &mut m.synchronization_nanoseconds,
            start.elapsed().as_nanos(),
            &mut m.measurement_saturated,
        );
        match sync {
            Ok(()) => Ok(()),
            Err(err) => Err(backend(op, Phase::Synchronize, err)),
        }
    }
}

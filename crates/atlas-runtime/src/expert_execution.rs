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
    #[allow(
        dead_code,
        reason = "the shared-expert fixture is included whole; unit tests use a subset"
    )]
    mod shared_fixtures {
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/support/shared_expert.rs"
        ));
    }
    use shared_fixtures::*;
    use std::collections::BTreeSet;

    const PUBLICATIONS: u64 = 27;
    const RELEASES: u64 = 26;

    struct Case {
        _directory: tempfile::TempDir,
        runtime: Runtime<ReferenceDeviceMemory>,
        input: ActivationId,
        result: Result<SchedulerActionOutcome, RuntimeError>,
        measurements: ExpertMeasurements,
        setup_events: usize,
    }
    fn case(spec: Spec, commit_after: Option<u64>, faults: ReferenceFaultPlan) -> Case {
        let (_directory, mut runtime, input, decision) = shared_fixture(spec, faults);
        let setup_events = ok(runtime.device_memory().probe().events()).len();
        if let Some(successful) = commit_after {
            runtime
                .activation_store
                .fail_commit_after_for_test(successful);
        }
        let mut measurements = ExpertMeasurements::default();
        let result = runtime.execute_expert_scheduler_action(
            SchedulerAction::ExecuteRouted {
                operation_index: 1,
                input: OperationInput::Activation {
                    execution: context(1),
                    activation: input,
                },
                decision,
            },
            &mut measurements,
        );
        Case {
            _directory,
            runtime,
            input,
            result,
            measurements,
            setup_events,
        }
    }
    impl Case {
        fn events(&self, operation: DeviceMemoryOperation) -> Vec<DeviceMemoryEvent> {
            ok(self.runtime.device_memory().probe().events())
                .into_iter()
                .skip(self.setup_events)
                .filter(|e| e.operation() == operation)
                .collect()
        }
        fn assert_only_the_input_remains(&self, label: &str) {
            assert_eq!(
                self.runtime.activation_store().resident_bytes(),
                8,
                "{label}"
            );
            assert_eq!(
                self.runtime.activation_store().reserved_bytes(),
                0,
                "{label}"
            );
            assert_eq!(read(&self.runtime, self.input), bytes(&INPUT), "{label}");
        }
        fn assert_one_explicit_release_each(&self, label: &str) {
            let releases: Vec<_> = self
                .events(DeviceMemoryOperation::Release)
                .into_iter()
                .filter(|e| e.release_kind() != Some(ReleaseKind::DropFallback))
                .collect();
            let unique: BTreeSet<_> = releases.iter().filter_map(|e| e.allocation()).collect();
            assert_eq!(unique.len(), releases.len(), "{label}: no double release");
        }
    }
    fn release_failures(error: &RuntimeError, found: &mut Vec<u64>) {
        match error {
            RuntimeError::ActivationRelease {
                source: BackendError::ReferenceMemoryFault { call, .. },
                ..
            } => found.push(*call),
            RuntimeError::ExpertCleanup { primary, secondary } => {
                release_failures(primary, found);
                release_failures(secondary, found);
            }
            RuntimeError::ActivationCleanup {
                primary, release, ..
            } => {
                release_failures(primary, found);
                if let Some(BackendError::ReferenceMemoryFault { call, .. }) = release.as_deref() {
                    found.push(*call);
                }
            }
            _ => {}
        }
    }
    fn has_numerical_fault(error: &RuntimeError) -> bool {
        match error {
            RuntimeError::ExpertBackend {
                source: BackendError::ReferenceNumericalFault { .. },
                ..
            } => true,
            RuntimeError::ExpertCleanup { primary, secondary } => {
                has_numerical_fault(primary) || has_numerical_fault(secondary)
            }
            RuntimeError::ActivationCleanup { primary, .. } => has_numerical_fault(primary),
            _ => false,
        }
    }
    #[test]
    fn a_clean_shared_run_publishes_twenty_seven_activations_and_releases_all_but_the_output() {
        let c = case(Spec::lifecycle(), None, ReferenceFaultPlan::new());
        assert!(c.result.is_ok(), "{:?}", c.result);
        assert_eq!(
            c.events(DeviceMemoryOperation::Allocate).len() as u64,
            PUBLICATIONS
        );
        assert_eq!(
            c.events(DeviceMemoryOperation::Release).len() as u64,
            RELEASES
        );
        c.assert_one_explicit_release_each("clean");
        assert_eq!(c.runtime.activation_store().resident_bytes(), 16);
        assert_eq!(c.runtime.activation_store().quarantined_bytes(), 0);
    }
    #[test]
    fn measurements_count_every_allocation_but_only_routed_experts() {
        let c = case(Spec::lifecycle(), None, ReferenceFaultPlan::new());
        assert!(c.result.is_ok(), "{:?}", c.result);
        let m = c.measurements;
        assert_eq!(m.executed_experts, 3);
        assert_eq!(m.allocated_outputs, PUBLICATIONS);
        assert_eq!(m.quarantined_bytes, 0);
        assert_eq!(m.cleanup, crate::CleanupStatus::Released);
        assert!(!m.measurement_saturated);
    }
    #[test]
    fn every_publication_commit_failure_releases_each_allocation_once_and_publishes_nothing() {
        for successful in 0..PUBLICATIONS {
            let c = case(
                Spec::lifecycle(),
                Some(successful),
                ReferenceFaultPlan::new(),
            );
            let label = format!("commit {successful}");
            match &c.result {
                Err(RuntimeError::ActivationStore {
                    source: ActivationStoreError::AccountingOverflow,
                    ..
                }) => {}
                other => panic!("{label}: {other:?}"),
            }
            c.assert_only_the_input_remains(&label);
            assert_eq!(
                c.runtime.activation_store().quarantined_bytes(),
                0,
                "{label}"
            );
            let allocations = c.events(DeviceMemoryOperation::Allocate).len() as u64;
            assert_eq!(allocations, successful + 1, "{label}");
            assert_eq!(
                c.events(DeviceMemoryOperation::Release).len() as u64,
                allocations,
                "{label}"
            );
            c.assert_one_explicit_release_each(&label);
        }
        let c = case(
            Spec::lifecycle(),
            Some(PUBLICATIONS),
            ReferenceFaultPlan::new(),
        );
        assert!(
            c.result.is_ok(),
            "the hook must not fire past the last commit"
        );
    }
    #[test]
    fn every_release_failure_is_reported_once_and_quarantines_exactly_those_bytes() {
        let baseline = case(Spec::lifecycle(), None, ReferenceFaultPlan::new());
        let releases = baseline.events(DeviceMemoryOperation::Release);
        assert_eq!(releases.len() as u64, RELEASES);
        let setup_releases = ok(baseline.runtime.device_memory().probe().events())
            .iter()
            .take(baseline.setup_events)
            .filter(|e| e.operation() == DeviceMemoryOperation::Release)
            .count() as u64;
        for call in 1..=RELEASES {
            let expected = &releases[call as usize - 1];
            let c = case(
                Spec::lifecycle(),
                None,
                ReferenceFaultPlan::new().fail_release_on_call(setup_releases + call),
            );
            let label = format!("release {call}");
            let error = match &c.result {
                Err(e) => e,
                Ok(_) => panic!("{label} must fail"),
            };
            let mut found = vec![];
            release_failures(error, &mut found);
            assert_eq!(
                found,
                vec![setup_releases + call],
                "{label}: exactly the injected failure, none fabricated or dropped: {error:?}"
            );
            c.assert_only_the_input_remains(&label);
            assert_eq!(
                c.runtime.activation_store().quarantined_bytes(),
                expected.byte_len(),
                "{label}"
            );
            c.assert_one_explicit_release_each(&label);
        }
    }
    #[test]
    fn every_allocation_failure_cleans_up_and_publishes_nothing() {
        let baseline = case(Spec::lifecycle(), None, ReferenceFaultPlan::new());
        let setup_allocations = ok(baseline.runtime.device_memory().probe().events())
            .iter()
            .take(baseline.setup_events)
            .filter(|e| e.operation() == DeviceMemoryOperation::Allocate)
            .count() as u64;
        for n in 1..=PUBLICATIONS {
            let c = case(
                Spec::lifecycle(),
                None,
                ReferenceFaultPlan::new().fail_allocate_on_call(setup_allocations + n),
            );
            let label = format!("allocation {n}");
            match &c.result {
                Err(RuntimeError::ActivationAllocation { .. }) => {}
                other => panic!("{label}: {other:?}"),
            }
            c.assert_only_the_input_remains(&label);
            assert_eq!(
                c.runtime.activation_store().quarantined_bytes(),
                0,
                "{label}"
            );
            let released = c.events(DeviceMemoryOperation::Release).len() as u64;
            assert_eq!(
                released,
                n - 1,
                "{label}: every earlier allocation released"
            );
            c.assert_one_explicit_release_each(&label);
        }
        let c = case(
            Spec::lifecycle(),
            None,
            ReferenceFaultPlan::new().fail_allocate_on_call(setup_allocations + PUBLICATIONS + 1),
        );
        assert!(c.result.is_ok());
    }
    #[test]
    fn every_backend_call_of_the_shared_expert_fails_typed_and_cleans_up() {
        use NumericalExecutionOperation as Stage;
        for (primitive, call, last) in [
            (NumericalPrimitive::BlockScaledFp8Linear, 1, 3),
            (NumericalPrimitive::BlockScaledFp8Linear, 2, 3),
            (NumericalPrimitive::BlockScaledFp8Linear, 3, 3),
            (NumericalPrimitive::Silu, 4, 4),
            (NumericalPrimitive::Multiply, 4, 4),
            (NumericalPrimitive::Residual, 3, 3),
            (NumericalPrimitive::Scale, 4, 4),
        ] {
            for phase in [Stage::Execute, Stage::Synchronize] {
                let c = case(
                    Spec::lifecycle(),
                    None,
                    ReferenceFaultPlan::new().fail_numerical_on_call(primitive, phase, call),
                );
                let label = format!("{primitive:?} {phase:?} {call}");
                match &c.result {
                    Err(RuntimeError::ExpertBackend {
                        phase: actual,
                        source:
                            BackendError::ReferenceNumericalFault {
                                primitive: p,
                                call: n,
                                ..
                            },
                        ..
                    }) if *actual == phase && *p == primitive && *n == call => {}
                    other => panic!("{label}: {other:?}"),
                }
                c.assert_only_the_input_remains(&label);
                assert_eq!(
                    c.runtime.activation_store().quarantined_bytes(),
                    0,
                    "{label}"
                );
                let allocations = c.events(DeviceMemoryOperation::Allocate).len();
                assert_eq!(
                    c.events(DeviceMemoryOperation::Release).len(),
                    allocations,
                    "{label}: every allocation released"
                );
                c.assert_one_explicit_release_each(&label);
                assert_eq!(c.measurements.cleanup, crate::CleanupStatus::Released);
                let beyond = case(
                    Spec::lifecycle(),
                    None,
                    ReferenceFaultPlan::new().fail_numerical_on_call(primitive, phase, last + 1),
                );
                assert!(beyond.result.is_ok(), "{label}: call {} exists", last + 1);
            }
        }
    }
    #[test]
    fn a_shared_expert_failure_keeps_the_primary_and_every_cleanup_failure_and_quarantines() {
        use NumericalExecutionOperation as Stage;
        let faults = ReferenceFaultPlan::new().fail_numerical_on_call(
            NumericalPrimitive::BlockScaledFp8Linear,
            Stage::Execute,
            3,
        );
        let baseline = case(Spec::lifecycle(), None, faults);
        assert!(has_numerical_fault(
            baseline.result.as_ref().expect_err("fault")
        ));
        let released = baseline.events(DeviceMemoryOperation::Release);
        assert_eq!(released.len(), 25);
        for call in 23..=25_u64 {
            let c = case(Spec::lifecycle(), None, faults.fail_release_on_call(call));
            let label = format!("release {call}");
            let error = c.result.as_ref().expect_err("primary");
            assert!(
                has_numerical_fault(error),
                "{label}: primary survives {error:?}"
            );
            let mut found = vec![];
            release_failures(error, &mut found);
            assert_eq!(found, vec![call], "{label}: {error:?}");
            assert_eq!(
                c.runtime.activation_store().quarantined_bytes(),
                released[call as usize - 1].byte_len(),
                "{label}"
            );
            assert_eq!(c.measurements.cleanup, crate::CleanupStatus::Quarantined);
            c.assert_only_the_input_remains(&label);
            c.assert_one_explicit_release_each(&label);
        }
    }
    #[test]
    fn an_unstaged_or_inconsistent_shared_group_refuses_before_any_backend_work() {
        let mut spec = Spec::lifecycle();
        spec.stage_shared = false;
        let (_d, mut r, input, decision) = shared_fixture(spec, ReferenceFaultPlan::new());
        let before = ok(r.device_memory().probe().timeline()).len();
        let error = run(&mut r, input, decision).expect_err("shared group is not resident");
        assert!(
            matches!(
                error,
                RuntimeError::DeviceStateNotReady { group, .. } if group.value() == SHARED_GROUP
            ),
            "{error:?}"
        );
        assert_eq!(ok(r.device_memory().probe().timeline()).len(), before);
        assert_eq!(r.activation_store().resident_bytes(), 8);

        for (tensor, field) in (0..2).flat_map(|t| (0..4).map(move |f| (t, f))) {
            let (_d, mut r, input, decision) =
                shared_fixture(Spec::lifecycle(), ReferenceFaultPlan::new());
            let expected = r
                .expected_groups
                .get_mut(&WeightGroupId::new(SHARED_GROUP))
                .expect("group");
            match field {
                0 => expected.tensors[tensor].role = TensorRole::Auxiliary,
                1 => expected.tensors[tensor].stored_dtype = StoredDType::U8,
                2 => expected.tensors[tensor].shape = vec![9, 9],
                _ => expected.tensors[tensor].byte_len += 1,
            };
            let before = ok(r.device_memory().probe().timeline()).len();
            assert!(
                run(&mut r, input, decision).is_err(),
                "tensor {tensor} field {field}"
            );
            assert_eq!(ok(r.device_memory().probe().timeline()).len(), before);
            assert_eq!(r.activation_store().resident_bytes(), 8);
            assert_eq!(r.activation_store().reserved_bytes(), 0);
        }
    }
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
            + atlas_backends::BlockScaledFp8LinearBackend
            + atlas_backends::RouterScoreReadbackBackend
            + SiluExecutionBackend
            + MultiplyExecutionBackend
            + ScaleExecutionBackend
            + ResidualExecutionBackend
            + ActivationQuantizationExecutionBackend
            + Bf16RoundingExecutionBackend,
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
use super::quantization_execution::{Timing, quantize_activation, round_bf16_in_place};
use atlas_backends::DeviceId;
use atlas_backends::{
    ActivationQuantizationExecutionBackend, Bf16RoundingExecutionBackend, BlockScaledFp8Geometry,
    BlockScaledFp8LinearBackend, LinearExecutionBackend, MultiplyExecutionBackend,
    NumericalExecutionOperation as Phase, ResidualExecutionBackend, ScaleExecutionBackend,
    SiluExecutionBackend,
};
use atlas_core::{
    ExecutionContext, ExpertPlan, ExpertSelection, RoutingDecision, RoutingWeightPlacement,
    RoutingWeightSource,
};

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
    Silu(ActivationId, u64, f32),
    Multiply(ActivationId, ActivationId, u64, f32),
    Scale(ActivationId, u64, f32),
    Add(ActivationId, ActivationId, u64),
}
impl Work {
    fn width(self) -> u64 {
        match self {
            Self::Quantize(_, columns, block) => columns + columns / block,
            Self::Project { rows, .. } => rows,
            Self::Silu(_, n, _)
            | Self::Multiply(_, _, n, _)
            | Self::Scale(_, n, _)
            | Self::Add(_, _, n) => n,
        }
    }
}
#[derive(Clone, Copy)]
enum ProjectionKind {
    Dense,
    PackedF4,
    BlockScaledFp8,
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
        atlas_utils::info!(execution_trace_id=execution.execution_trace_id().value(),token_id=execution.token_id().value(),token_position=execution.token_position().value(),operation_index,layer,backend_kind=self.device_memory.device().backend().name(),device_ordinal=self.device_memory.device().ordinal(),result=if success{"completed"}else{"failed"},expert_execution=true,scope=scope,execution_nanoseconds=m.execution_nanoseconds,synchronization_nanoseconds=m.synchronization_nanoseconds,quarantined_bytes=m.quarantined_bytes,cleanup=?m.cleanup,"selected expert operation finished");
    }
    fn validate_expert_group(
        &self,
        operation: usize,
        p: ExpertPlan,
        group: WeightGroupId,
        shared: bool,
    ) -> Result<(), RuntimeError> {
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
                let checked = if shared {
                    let scale = spec
                        .quantization()
                        .and_then(|q| q.scale())
                        .and_then(|id| self.plan.tensor(id));
                    p.validate_shared_projection(t.role, spec, scale)
                } else {
                    p.validate_projection(t.role, spec)
                };
                match checked {
                    Ok(()) => {}
                    Err(error) => {
                        atlas_utils::warn!(
                            operation_index = operation,
                            group_id = group.value(),
                            shared_expert = shared,
                            error = ?error,
                            "expert projection violates the plan contract"
                        );
                        return Err(contract(operation));
                    }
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
        Ok(())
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
            match self.validate_expert_group(operation, p, s.group(), false) {
                Ok(()) => {}
                Err(e) => return Err(e),
            }
        }
        // The shared expert is executed after every routed expert, so it must be
        // as validated and resident as they are before any output is allocated.
        if let Some(shared) = p.shared_group() {
            match self.validate_expert_group(operation, p, shared, true) {
                Ok(()) => {}
                Err(e) => return Err(e),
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
        slots: &mut [Option<ActivationId>; EXPERT_SLOTS],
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
impl<B> Runtime<B>
where
    B: LinearExecutionBackend
        + BlockScaledFp8LinearBackend
        + SiluExecutionBackend
        + MultiplyExecutionBackend
        + ScaleExecutionBackend
        + ResidualExecutionBackend
        + ActivationQuantizationExecutionBackend
        + Bf16RoundingExecutionBackend,
    B: atlas_backends::PackedF4ExecutionBackend,
{
    /// Executes the selected expert contributions in ascending candidate order and
    /// then the declared shared expert, summing them into one F32 row. No
    /// auxiliary or residual path is implied, and this method never loads or
    /// evicts weights.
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
                let mut slots = [None; EXPERT_SLOTS];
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
        slots: &mut [Option<ActivationId>; EXPERT_SLOTS],
        m: &mut ExpertMeasurements,
    ) -> Result<Pending<B::Allocation>, RuntimeError> {
        // The reference sums the selected experts into an F32 row in ascending
        // expert order, whatever their rank (the oracle loops expert ids upward).
        // Each expert is independent, so execution order cannot change a result,
        // but the F32 accumulation order does: contributions are executed and
        // added in ascending candidate ordinal, not in rank order. The shared
        // expert, which the reference adds after the routed loop, follows last.
        // Per-expert evidence stays keyed by rank.
        let candidates: Vec<WeightGroupId> = match self
            .plan
            .operations()
            .get(op)
            .and_then(|operation| operation.routed_weight_groups())
        {
            Some(routed) => routed.candidates().collect(),
            None => return Err(contract(op)),
        };
        let mut ordered: Vec<(usize, ExpertSelection)> =
            Vec::with_capacity(decision.selections().len());
        for selection in decision.selections() {
            match candidates.iter().position(|id| *id == selection.group()) {
                Some(ordinal) => ordered.push((ordinal, selection)),
                None => return Err(contract(op)),
            }
        }
        ordered.sort_by_key(|(ordinal, _)| *ordinal);
        for (candidate_ordinal, selection) in ordered {
            let before_exec = m.execution_nanoseconds;
            let before_sync = m.synchronization_nanoseconds;
            let scale = match routing_weight(p, selection) {
                Some(v) => v,
                None => return Err(contract(op)),
            };
            let result =
                self.build_contribution(op, e, p, input, selection.group(), Some(scale), slots, m);
            atlas_utils::info!(
                execution_trace_id = e.execution_trace_id().value(),
                token_id = e.token_id().value(),
                token_position = e.token_position().value(),
                operation_index = op,
                layer,
                group_id = selection.group().value(),
                selection_rank = selection.rank(),
                candidate_ordinal,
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
            match self.accumulate_contribution(op, e, p, contribution, slots, m) {
                Ok(()) => {}
                Err(e) => return Err(e),
            }
        }
        if let Some(shared) = p.shared_group() {
            let before_exec = m.execution_nanoseconds;
            let before_sync = m.synchronization_nanoseconds;
            // Weight 1.0: no Scale stage runs, rather than multiplying by one.
            let result = self.build_contribution(op, e, p, input, shared, None, slots, m);
            atlas_utils::info!(
                execution_trace_id = e.execution_trace_id().value(),
                token_id = e.token_id().value(),
                token_position = e.token_position().value(),
                operation_index = op,
                layer,
                group_id = shared.value(),
                shared_expert = true,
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
                "shared expert execution finished"
            );
            // Not counted in `executed_experts`: that counts routed selections.
            let contribution = match result {
                Ok(v) => v,
                Err(e) => return Err(e),
            };
            match self.accumulate_contribution(op, e, p, contribution, slots, m) {
                Ok(()) => {}
                Err(e) => return Err(e),
            }
        }
        let acc = match slots[5] {
            Some(v) => v,
            None => return Err(contract(op)),
        };
        // One explicit final staging copy avoids exposing the final output if a
        // later temporary release fails. No activation pooling is involved.
        // Under a quantized-input policy the reference casts the summed row to BF16.
        let round = self.rounds_to_bf16();
        self.stage_expert(op, e, Work::Scale(acc, p.hidden_size(), 1.), round, m)
    }
    fn accumulate_contribution(
        &mut self,
        op: usize,
        e: ExecutionContext,
        p: ExpertPlan,
        contribution: ActivationId,
        slots: &mut [Option<ActivationId>; EXPERT_SLOTS],
        m: &mut ExpertMeasurements,
    ) -> Result<(), RuntimeError> {
        match slots[5] {
            None => {
                slots[0] = None;
                slots[5] = Some(contribution);
                Ok(())
            }
            Some(acc) => {
                let next = match self.expert_intermediate(
                    op,
                    e,
                    Work::Add(acc, contribution, p.hidden_size()),
                    false,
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
                Ok(())
            }
        }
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
        group: WeightGroupId,
        scale: Option<f32>,
        slots: &mut [Option<ActivationId>; EXPERT_SLOTS],
        m: &mut ExpertMeasurements,
    ) -> Result<ActivationId, RuntimeError> {
        let h = p.hidden_size();
        let n = p.intermediate_size();
        // Under a quantized-input policy every projection reads a quantized copy of its
        // input and returns BF16, and the routing-weighted (or, for the shared expert,
        // plain) product is rounded to BF16 before the down projection quantizes it.
        let qat = self.qat_mode();
        let quantized = qat.is_some();
        let rounds = qat.is_some_and(|mode| mode.bf16);
        if quantized
            && scale.is_some()
            && p.weight_placement() != RoutingWeightPlacement::BeforeDown
        {
            // The reference weights the activation before the down projection only.
            return Err(contract(op));
        }
        macro_rules! quantize {
            ($source:expr, $columns:expr) => {
                match qat {
                    Some(mode) => match self.expert_intermediate(
                        op,
                        e,
                        Work::Quantize($source, $columns, mode.activation_block),
                        false,
                        slots,
                        QUANTIZED_SLOT,
                        m,
                    ) {
                        Ok(v) => v,
                        Err(e) => return Err(e),
                    },
                    None => $source,
                }
            };
        }
        let projection_input = quantize!(input, h);
        for (i, role) in [TensorRole::ExpertGateWeight, TensorRole::ExpertUpWeight]
            .into_iter()
            .enumerate()
        {
            let w = Work::Project {
                group,
                role,
                input: projection_input,
                columns: h,
                rows: n,
                quantized,
            };
            match self.expert_intermediate(op, e, w, rounds, slots, i, m) {
                Ok(_) => {}
                Err(e) => return Err(e),
            }
        }
        match self.retire_expert(slots, QUANTIZED_SLOT) {
            Ok(()) => {}
            Err(e) => return Err(e),
        };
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
            false,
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
            rounds && scale.is_none(),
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
        let down = |source: ActivationId| Work::Project {
            group,
            role: TensorRole::ExpertDownWeight,
            input: source,
            columns: n,
            rows: h,
            quantized,
        };
        let scale = match scale {
            Some(v) => v,
            None => {
                let down_input = quantize!(product, n);
                let result =
                    match self.expert_intermediate(op, e, down(down_input), rounds, slots, 0, m) {
                        Ok(v) => v,
                        Err(e) => return Err(e),
                    };
                for i in [3, QUANTIZED_SLOT] {
                    match self.retire_expert(slots, i) {
                        Ok(()) => {}
                        Err(e) => return Err(e),
                    }
                }
                return Ok(result);
            }
        };
        let first = match p.weight_placement() {
            RoutingWeightPlacement::BeforeDown => Work::Scale(product, n, scale),
            RoutingWeightPlacement::AfterDown => down(product),
        };
        let mid = match self.expert_intermediate(op, e, first, rounds, slots, 4, m) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        match self.retire_expert(slots, 3) {
            Ok(()) => {}
            Err(e) => return Err(e),
        };
        let (last, last_rounds) = match p.weight_placement() {
            RoutingWeightPlacement::BeforeDown => {
                let down_input = quantize!(mid, n);
                (down(down_input), rounds)
            }
            RoutingWeightPlacement::AfterDown => (Work::Scale(mid, h, scale), false),
        };
        let result = match self.expert_intermediate(op, e, last, last_rounds, slots, 0, m) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        for i in [4, QUANTIZED_SLOT] {
            match self.retire_expert(slots, i) {
                Ok(()) => {}
                Err(e) => return Err(e),
            }
        }
        Ok(result)
    }
    #[allow(
        clippy::too_many_arguments,
        reason = "explicit execution context, work, rounding, temporary ownership and measurements"
    )]
    fn expert_intermediate(
        &mut self,
        op: usize,
        e: ExecutionContext,
        work: Work,
        round: bool,
        slots: &mut [Option<ActivationId>; EXPERT_SLOTS],
        index: usize,
        m: &mut ExpertMeasurements,
    ) -> Result<ActivationId, RuntimeError> {
        let pending = match self.stage_expert(op, e, work, round, m) {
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
        round: bool,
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
        match self.execute_expert_work(op, work, round, &mut staged, m) {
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
    fn execute_expert_quantize(
        &mut self,
        op: usize,
        input: ActivationId,
        columns: u64,
        block: u64,
        staged: &mut StagedDeviceActivation<B::Allocation>,
        m: &mut ExpertMeasurements,
    ) -> Result<(), RuntimeError> {
        let device = self.device_memory.device().id();
        let x = match view(&self.activation_store, input, columns, device, op) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let allocation = match staged.allocation_mut(0) {
            Some(v) => v,
            None => return Err(contract(op)),
        };
        let mut timing = Timing {
            execution: &mut m.execution_nanoseconds,
            synchronization: &mut m.synchronization_nanoseconds,
            saturated: &mut m.measurement_saturated,
        };
        match quantize_activation(
            &mut self.device_memory,
            x,
            columns,
            block,
            allocation,
            &mut timing,
        ) {
            Ok(()) => Ok(()),
            Err(failure) => {
                let (phase, source) = failure.into_parts();
                Err(backend(op, phase, source))
            }
        }
    }
    fn execute_expert_work(
        &mut self,
        op: usize,
        work: Work,
        round: bool,
        staged: &mut StagedDeviceActivation<B::Allocation>,
        m: &mut ExpertMeasurements,
    ) -> Result<(), RuntimeError> {
        if let Work::Quantize(input, columns, block) = work {
            return self.execute_expert_quantize(op, input, columns, block, staged, m);
        }
        let device = self.device_memory.device().id();
        let av = |id, n| view(&self.activation_store, id, n, device, op);
        let allocation = match staged.allocation_mut(0) {
            Some(v) => v,
            None => return Err(contract(op)),
        };
        let output = match DeviceAllocationViewMut::new(&mut *allocation, 0, work.width() * 4) {
            Ok(v) => v,
            Err(err) => return Err(backend(op, Phase::Execute, err)),
        };
        let start = Instant::now();
        let mut projection = ProjectionKind::Dense;
        let result = match work {
            Work::Quantize(..) => return Err(contract(op)),
            Work::Project {
                group,
                role,
                input,
                columns,
                rows,
                quantized,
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
                let (x, activation_scales, block) = if quantized {
                    let block = match self.qat_mode() {
                        Some(mode) => mode.activation_block,
                        None => return Err(contract(op)),
                    };
                    match quantized_views(&self.activation_store, input, columns, block, device, op)
                    {
                        Ok((values, scales)) => (values, Some(scales), block),
                        Err(e) => return Err(e),
                    }
                } else {
                    match av(input, columns) {
                        Ok(v) => (v, None, 0),
                        Err(e) => return Err(e),
                    }
                };
                let w = match weight(&self.device_store, group, id, op) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                if spec.packed_layout().is_some() {
                    projection = ProjectionKind::PackedF4;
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
                    match activation_scales {
                        Some(a) => self
                            .device_memory
                            .execute_packed_f4_with_activation_scales_to_f32(
                                x, a, block, w, scales, geometry, output,
                            ),
                        None => self
                            .device_memory
                            .execute_packed_f4_to_f32(x, w, scales, geometry, output),
                    }
                } else if spec.stored_dtype() == StoredDType::F8E4M3 {
                    projection = ProjectionKind::BlockScaledFp8;
                    let scale_id = match spec.quantization().and_then(|q| q.scale()) {
                        Some(v) => v,
                        None => return Err(contract(op)),
                    };
                    let scales = match weight(&self.device_store, group, scale_id, op) {
                        Ok(v) => v,
                        Err(e) => return Err(e),
                    };
                    let geometry = match BlockScaledFp8Geometry::new(columns, rows) {
                        Ok(v) => v,
                        Err(e) => return Err(backend(op, Phase::Execute, e)),
                    };
                    match activation_scales {
                        Some(a) => self
                            .device_memory
                            .execute_block_scaled_fp8_linear_with_activation_scales_to_f32(
                                x, a, w, scales, geometry, output,
                            ),
                        None => self
                            .device_memory
                            .execute_block_scaled_fp8_linear_to_f32(x, w, scales, geometry, output),
                    }
                } else if quantized {
                    // The reference defines no quantized arithmetic for dense projections.
                    return Err(contract(op));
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
            Work::Quantize(..) => self.device_memory.synchronize_activation_quantization(),
            Work::Project { .. } => match projection {
                ProjectionKind::PackedF4 => self.device_memory.synchronize_packed_f4(),
                ProjectionKind::BlockScaledFp8 => {
                    self.device_memory.synchronize_block_scaled_fp8_linear()
                }
                ProjectionKind::Dense => self.device_memory.synchronize_linear_execution(),
            },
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
            Ok(()) => {}
            Err(err) => return Err(backend(op, Phase::Synchronize, err)),
        }
        if !round {
            return Ok(());
        }
        let mut timing = Timing {
            execution: &mut m.execution_nanoseconds,
            synchronization: &mut m.synchronization_nanoseconds,
            saturated: &mut m.measurement_saturated,
        };
        match round_bf16_in_place(
            &mut self.device_memory,
            allocation,
            0,
            work.width(),
            &mut timing,
        ) {
            Ok(()) => Ok(()),
            Err(failure) => {
                let (phase, source) = failure.into_parts();
                Err(backend(op, phase, source))
            }
        }
    }
}

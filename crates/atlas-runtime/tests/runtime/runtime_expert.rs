use atlas_backend::*;
use atlas_backend_cpu::*;
#[cfg(feature = "rocm")]
use atlas_backend_rocm::*;
use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_core::*;
use atlas_runtime::*;
mod fixtures {
    include!("support/expert.rs");
}
use fixtures::*;
#[test]
fn explicit_output_eviction_and_shutdown_drop_never_double_release() {
    for fail in [false, true] {
        let (_d, mut r, input, decision) = fixture(
            80,
            if fail {
                ReferenceFaultPlan::new().fail_release_on_call(12)
            } else {
                ReferenceFaultPlan::new()
            },
        );
        let probe = r.device_memory().probe();
        let output = match ok(run(&mut r, input, decision)) {
            SchedulerActionOutcome::Executed { activation, .. } => activation,
            _ => panic!("output"),
        };
        let result = r.evict_activation(output);
        assert_eq!(result.is_err(), fail);
        assert_eq!(
            r.activation_store().quarantined_bytes(),
            if fail { 8 } else { 0 }
        );
        assert_eq!(read(&r, input), bytes(&[1., 2.]));
        drop(r);
        let events = ok(probe.timeline());
        let mut completed = std::collections::BTreeMap::new();
        for e in events {
            if e.operation() == ReferenceOperation::Memory(DeviceMemoryOperation::Release)
                && e.outcome() == DeviceMemoryOutcome::Completed
            {
                *completed
                    .entry(e.allocation().map(|id| id.value()))
                    .or_insert(0) += 1;
            }
        }
        assert!(completed.values().all(|count| *count == 1));
    }
}
#[test]
fn packed_expert_uses_explicit_scales_and_matches_literal_cpu_output() {
    let d = ok(tempfile::tempdir());
    let path = d.path().join("packed.safetensors");
    let mut ts = vec![TensorSpec::new(
        TensorId::new(0),
        "input",
        vec![1, 2],
        StoredDType::F32,
        None,
    )];
    let mut members = vec![];
    let mut header = serde_json::Map::new();
    let mut data = bytes(&[1., 2.]);
    header.insert(
        "input".into(),
        serde_json::json!({"dtype":"F32","shape":[1,2],"data_offsets":[0,8]}),
    );
    for (i, (weight_role, scale_role, values)) in [
        (
            TensorRole::ExpertGateWeight,
            TensorRole::ExpertGateScale,
            [0x02, 0x00],
        ),
        (
            TensorRole::ExpertUpWeight,
            TensorRole::ExpertUpScale,
            [0x04, 0x00],
        ),
        (
            TensorRole::ExpertDownWeight,
            TensorRole::ExpertDownScale,
            [0x02, 0x04],
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let w = TensorId::new(i as u64 * 2 + 1);
        let s = TensorId::new(i as u64 * 2 + 2);
        let name = format!("weight{i}");
        let scale = format!("scale{i}");
        ts.push(TensorSpec::new_packed(
            w,
            &name,
            vec![2, 1],
            StoredDType::I8,
            Some(QuantizationMetadata::new_block([1, 32], Some(s))),
            PackedTensorLayout::new(
                LogicalElementKind::Float4E2M1,
                vec![2, 2],
                1,
                2,
                PackedElementOrder::LowThenHigh,
            ),
        ));
        ts.push(TensorSpec::new(
            s,
            &scale,
            vec![2, 1],
            StoredDType::F8E8M0,
            None,
        ));
        members.push(WeightGroupMember::new(w, weight_role));
        members.push(WeightGroupMember::new(s, scale_role));
        for (name, dtype, payload) in [(name, "I8", values), (scale, "F8_E8M0", [127, 127])] {
            let start = data.len();
            data.extend(payload);
            header.insert(
                name,
                serde_json::json!({"dtype":dtype,"shape":[2,1],"data_offsets":[start,data.len()]}),
            );
        }
    }
    let p = ok(ExpertPlan::new(
        2,
        2,
        0.,
        RoutingWeightSource::Normalized,
        RoutingWeightPlacement::BeforeDown,
    ));
    let plan = ok(ModelPlan::new(
        "packed",
        ts,
        vec![
            WeightGroup::new(
                WeightGroupId::new(0),
                WeightGroupKind::Embedding,
                vec![WeightGroupMember::new(TensorId::new(0), TensorRole::Weight)],
            ),
            WeightGroup::new(
                WeightGroupId::new(1),
                WeightGroupKind::Expert {
                    layer: 0,
                    expert: 0,
                },
                members,
            ),
        ],
        vec![
            Operation::new(OperationKind::Embedding, vec![WeightGroupId::new(0)]),
            Operation::with_routed_weights(
                OperationKind::SparseExperts { layer: 0 },
                vec![],
                vec![WeightGroupId::new(1)],
                1,
            )
            .with_expert_execution(p),
        ],
    ));
    let h = ok(serde_json::to_vec(&header));
    let mut file = (h.len() as u64).to_le_bytes().to_vec();
    file.extend(h);
    file.extend(data);
    ok(std::fs::write(&path, file));
    let mut r = ok(Runtime::new(
        plan,
        ok(CheckpointIndex::open(CheckpointSource::SingleFile(path))),
        HostStoreCapacity::new(20),
        ok(RuntimeDeviceCapacity::new(
            DeviceStoreCapacity::new(20),
            ActivationStoreCapacity::new(40),
        )),
        ReferenceDeviceMemory::with_reported_capacity(60),
    ));
    let mut input = None;
    for a in ok(r.next_actions(
        0,
        Some(OperationInput::Token {
            execution: context(0),
        }),
        None,
    )) {
        if let SchedulerActionOutcome::Executed { activation, .. } =
            ok(r.execute_embedding_scheduler_action(a))
        {
            input = Some(activation);
        }
    }
    let input = input.expect("input");
    for a in [
        SchedulerAction::EnsureHost {
            group: WeightGroupId::new(1),
            operation_index: 1,
            execution: context(0),
        },
        SchedulerAction::EnsureDevice {
            group: WeightGroupId::new(1),
            operation_index: 1,
            execution: context(0),
        },
    ] {
        ok(r.execute_scheduler_action(a));
    }
    let output = match ok(run(
        &mut r,
        input,
        RoutingDecision::new(vec![ExpertSelection::new(
            WeightGroupId::new(1),
            0,
            1.,
            Some(1.),
        )]),
    )) {
        SchedulerActionOutcome::Executed { activation, .. } => activation,
        _ => panic!("output"),
    };
    assert_eq!(read(&r, output), bytes(&[1.4621172, 2.9242344]));
    assert_eq!(read(&r, input), bytes(&[1., 2.]));
}
#[test]
#[cfg(feature = "rocm")]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn rocm_selected_experts_match_runtime_cpu_oracle() {
    let ordinal = std::env::var("ATLAS_ROCM_TEST_ORDINAL")
        .map(|s| ok(s.parse()))
        .unwrap_or(0);
    let device = ok(select_device(
        &ok(RocmBackend::new().enumerate_devices()),
        DeviceSelection::Exact(DeviceId::new(atlas_backend_rocm::ROCM_BACKEND, ordinal)),
    ));
    println!(
        "Atlas DeviceId={:?} ROCm ordinal={ordinal} device={} architecture={}",
        device.id(),
        device.name(),
        device.architecture().unwrap_or("unknown")
    );
    let started = std::time::Instant::now();
    let (_d, mut cpu, input, decision) = fixture(80, ReferenceFaultPlan::new());
    let expected = match ok(run(&mut cpu, input, decision)) {
        SchedulerActionOutcome::Executed { activation, .. } => read(&cpu, activation),
        _ => panic!("CPU output"),
    };
    let (_g, mut r, input, decision) = fixture_backend(80, ok(RocmDeviceMemory::open(device)));
    let mut m = ExpertMeasurements::default();
    let output = match ok(r.execute_expert_scheduler_action(
        SchedulerAction::ExecuteRouted {
            operation_index: 1,
            input: OperationInput::Activation {
                execution: context(1),
                activation: input,
            },
            decision,
        },
        &mut m,
    )) {
        SchedulerActionOutcome::Executed { activation, .. } => activation,
        _ => panic!("GPU output"),
    };
    let a = r.activation_store().activation(output).expect("output");
    let actual = ok(r.device_memory().read_allocation_bytes(
        a.allocations()[0].allocation(),
        0,
        a.byte_len(),
    ));
    for (a, e) in actual
        .as_chunks::<4>()
        .0
        .iter()
        .zip(expected.as_chunks::<4>().0.iter())
    {
        let a = f32::from_le_bytes(*a);
        let e = f32::from_le_bytes(*e);
        assert!((a - e).abs() <= 2e-6 * (1. + e.abs()));
    }
    assert_eq!(r.device_store().resident_bytes(), 152);
    assert!(r.device_store().group(WeightGroupId::new(3)).is_none());
    assert_eq!(r.activation_store().resident_bytes(), 16);
    println!(
        "selected experts checkpoint_bytes=152 h2d_bytes=152 activation_resident_bytes=16 execution_ns={} synchronization_ns={} elapsed_us={}",
        m.execution_nanoseconds,
        m.synchronization_nanoseconds,
        started.elapsed().as_micros()
    );
    ok(r.evict_activation(output));
    ok(r.evict_activation(input));
    for group in [0, 1, 2] {
        ok(r.evict_device_group(WeightGroupId::new(group)));
    }
}
fn waits_so_far(r: &Runtime<ReferenceDeviceMemory>) -> u64 {
    ok(r.device_memory().probe().timeline())
        .iter()
        .filter(|event| {
            event.operation() == ReferenceOperation::Memory(DeviceMemoryOperation::Synchronize)
        })
        .count() as u64
}
/// The wait indices (counted over every wait of the backend, fixture setup
/// included) that one fault-free `run` issues.
fn run_wait_calls() -> std::ops::RangeInclusive<u64> {
    let (_d, mut r, input, decision) = fixture(80, ReferenceFaultPlan::new());
    let setup = waits_so_far(&r);
    ok(run(&mut r, input, decision));
    let total = waits_so_far(&r);
    assert!(
        total >= setup + 6,
        "only {} waits in the run",
        total - setup
    );
    setup + 1..=total
}
#[test]
fn allocation_linear_and_release_faults_remain_bounded_and_preserve_valid_residency() {
    for call in 9..=20 {
        let (_d, mut r, input, decision) =
            fixture(80, ReferenceFaultPlan::new().fail_allocate_on_call(call));
        assert!(run(&mut r, input, decision).is_err(), "allocation {call}");
        assert_eq!(read(&r, input), bytes(&[1., 2.]));
        assert_eq!(r.activation_store().resident_bytes(), 8);
        assert_eq!(r.activation_store().reserved_bytes(), 0);
    }
    for call in 1..=6 {
        let faults = ReferenceFaultPlan::new().fail_execute_linear_on_call(call);
        let (_d, mut r, input, decision) = fixture(80, faults);
        assert!(run(&mut r, input, decision).is_err());
        assert_eq!(r.activation_store().resident_bytes(), 8);
        assert_eq!(r.device_store().resident_bytes(), 152);
    }
    for call in run_wait_calls() {
        let faults = ReferenceFaultPlan::new().fail_wait_on_call(call);
        let (_d, mut r, input, decision) = fixture(80, faults);
        assert!(run(&mut r, input, decision).is_err(), "wait {call}");
        assert_eq!(r.activation_store().resident_bytes(), 8);
        assert_eq!(r.device_store().resident_bytes(), 152);
    }
    for call in 1..=11 {
        let (_d, mut r, input, decision) =
            fixture(80, ReferenceFaultPlan::new().fail_release_on_call(call));
        assert!(run(&mut r, input, decision).is_err(), "release {call}");
        assert_eq!(read(&r, input), bytes(&[1., 2.]));
        assert!(r.activation_store().quarantined_bytes() > 0);
        assert_eq!(r.activation_store().resident_bytes(), 8);
        assert_eq!(r.activation_store().reserved_bytes(), 0);
    }
}
#[test]
fn output_capacity_refusal_precedes_allocation_and_rejects_invalid_decisions() {
    let (_d, mut r, input, decision) = fixture(8, ReferenceFaultPlan::new());
    let before = ok(r.device_memory().probe().timeline()).len();
    assert!(matches!(
        run(&mut r, input, decision.clone()),
        Err(RuntimeError::InsufficientActivationCapacity { .. })
    ));
    assert_eq!(ok(r.device_memory().probe().timeline()).len(), before);
    for bad in [
        RoutingDecision::new(vec![]),
        RoutingDecision::new(vec![ExpertSelection::new(
            WeightGroupId::new(3),
            0,
            1.,
            Some(1.),
        )]),
        RoutingDecision::new(vec![ExpertSelection::new(
            WeightGroupId::new(1),
            1,
            1.,
            Some(1.),
        )]),
    ] {
        assert!(run(&mut r, input, bad).is_err());
    }
    assert_eq!(r.activation_store().resident_bytes(), 8);
    assert_eq!(read(&r, input), bytes(&[1., 2.]));
}
#[test]
fn selected_experts_produce_literal_weighted_output_and_never_touch_unselected() {
    let (_d, mut r, input, decision) = fixture(80, ReferenceFaultPlan::new());
    for _ in 0..12 {
        let output = match ok(run(&mut r, input, decision.clone())) {
            SchedulerActionOutcome::Executed { activation, .. } => activation,
            _ => panic!("output"),
        };
        for (a, e) in read(&r, output)
            .as_chunks::<4>()
            .0
            .iter()
            .zip([2.010411, 4.020822])
        {
            assert!((f32::from_le_bytes(*a) - e).abs() < 1e-6);
        }
        assert_eq!(read(&r, input), bytes(&[1., 2.]));
        assert!(r.device_store().group(WeightGroupId::new(3)).is_none());
        ok(r.evict_activation(output));
        assert_eq!(r.activation_store().resident_bytes(), 8);
    }
}
#[test]
fn every_numerical_fault_cleans_intermediates_without_publishing_or_damaging_input() {
    for p in [
        NumericalPrimitive::GatedProduct,
        NumericalPrimitive::Scale,
        NumericalPrimitive::Residual,
    ] {
        let (_d, mut r, input, decision) =
            fixture(80, ReferenceFaultPlan::new().fail_numerical_on_call(p, 1));
        assert!(run(&mut r, input, decision).is_err());
        assert_eq!(read(&r, input), bytes(&[1., 2.]));
        assert_eq!(r.activation_store().resident_bytes(), 8);
        assert_eq!(r.activation_store().reserved_bytes(), 0);
        assert_eq!(r.device_store().resident_bytes(), 152);
    }
    for call in run_wait_calls() {
        let (_d, mut r, input, decision) =
            fixture(80, ReferenceFaultPlan::new().fail_wait_on_call(call));
        assert!(run(&mut r, input, decision).is_err(), "wait {call}");
        assert_eq!(read(&r, input), bytes(&[1., 2.]));
        assert_eq!(r.activation_store().resident_bytes(), 8);
        assert_eq!(r.activation_store().reserved_bytes(), 0);
        assert_eq!(r.device_store().resident_bytes(), 152);
    }
}
#[test]
fn selected_scheduler_accepts_explicit_normalized_weights_without_inventing_softmax() {
    let (_d, r, input, decision) = fixture(80, ReferenceFaultPlan::new());
    assert!(
        r.next_actions(
            1,
            Some(OperationInput::Activation {
                execution: context(1),
                activation: input
            }),
            Some(&decision)
        )
        .is_ok()
    );
}
#[allow(
    dead_code,
    reason = "the shared-expert fixture is included whole; this target uses a subset"
)]
mod shared_fixtures {
    include!("support/shared_expert.rs");
}
use shared_fixtures::*;
fn run_shared(spec: Spec) -> Vec<f32> {
    let (_d, mut r, input, decision) = shared_fixture(spec, ReferenceFaultPlan::new());
    let outcome = ok(run(&mut r, input, decision));
    let words = output_words(&r, outcome);
    assert_eq!(read(&r, input), bytes(&INPUT));
    assert_eq!(r.activation_store().reserved_bytes(), 0);
    assert_eq!(r.activation_store().quarantined_bytes(), 0);
    assert_eq!(r.activation_store().resident_bytes(), 16);
    words
}
fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}
#[test]
fn routed_experts_accumulate_in_ascending_candidate_order_not_rank_order() {
    let spec = Spec::ordering(false);
    let want = expected(&spec);
    // The fixture is only meaningful if the two summation orders differ in f32.
    assert_ne!(bits(&want.ascending), bits(&want.rank_order));
    assert_eq!(bits(&run_shared(spec)), bits(&want.ascending));
}
#[test]
fn shared_expert_is_added_after_the_ascending_routed_sum_with_weight_one() {
    let spec = Spec::ordering(true);
    let want = expected(&spec);
    assert_ne!(bits(&want.ascending), bits(&want.rank_order));
    assert_ne!(
        bits(&want.ascending),
        bits(&expected(&Spec::ordering(false)).ascending),
        "the shared output must change the sum"
    );
    assert_eq!(bits(&run_shared(spec)), bits(&want.ascending));
}
#[test]
fn shared_expert_is_added_last_not_first() {
    let spec = Spec::shared_dominates();
    let want = expected(&spec);
    assert_ne!(bits(&want.ascending), bits(&want.shared_first));
    assert_eq!(bits(&run_shared(spec)), bits(&want.ascending));
}
#[test]
fn with_zero_routed_weights_the_output_is_exactly_the_shared_expert() {
    let mut spec = Spec::ordering(true);
    spec.targets = [0.; 3];
    let want = expected(&spec);
    assert_eq!(bits(&want.ascending), bits(&want.shared));
    assert_eq!(bits(&run_shared(spec)), bits(&want.shared));
}
#[test]
fn shared_expert_uses_the_plan_clamp_gate_upper_only_and_up_symmetric() {
    let mut spec = Spec::shared_dominates();
    spec.targets = [1., 1., 1.];
    spec.clamp = 1.5;
    let clamped = expected(&spec);
    let mut unclamped = spec;
    unclamped.clamp = 0.;
    assert_ne!(
        bits(&clamped.shared),
        bits(&expected(&unclamped).shared),
        "the clamp must reach the shared projections"
    );
    // Gate 2.0 and 6.0 clamp to 1.5 while -1.75 stays; up -3.0 clamps to -1.5.
    assert_eq!(bits(&run_shared(spec)), bits(&clamped.ascending));
}
#[test]
fn shared_expert_runs_after_every_routed_expert_with_no_routing_scale() {
    let (_d, mut r, input, decision) = shared_fixture(Spec::lifecycle(), ReferenceFaultPlan::new());
    let probe = r.device_memory().probe();
    let before = ok(probe.timeline()).len();
    ok(run(&mut r, input, decision));
    let mut sequence = vec![];
    for event in ok(probe.timeline()).into_iter().skip(before) {
        if event.outcome() != DeviceMemoryOutcome::Completed {
            continue;
        }
        match event.operation() {
            ReferenceOperation::ExecuteLinear => sequence.push("linear"),
            ReferenceOperation::Numerical {
                primitive,
                operation: NumericalExecutionOperation::Execute,
            } => sequence.push(match primitive {
                NumericalPrimitive::BlockScaledFp8Linear => "fp8",
                NumericalPrimitive::GatedProduct => "gated_product",
                NumericalPrimitive::Scale => "scale",
                NumericalPrimitive::Residual => "residual",
                other => panic!("unexpected primitive {other:?}"),
            }),
            _ => {}
        }
    }
    let routed = ["linear", "linear", "gated_product", "linear", "scale"];
    let mut expected_sequence = vec![];
    expected_sequence.extend(routed);
    expected_sequence.extend(routed);
    expected_sequence.push("residual");
    expected_sequence.extend(routed);
    expected_sequence.push("residual");
    // Gate, up, fused SiLU and product, down: no routing scale. Then the one residual add.
    expected_sequence.extend(["fp8", "fp8", "gated_product", "fp8", "residual"]);
    // The final staging copy of the combined row.
    expected_sequence.push("scale");
    assert_eq!(sequence, expected_sequence);
}

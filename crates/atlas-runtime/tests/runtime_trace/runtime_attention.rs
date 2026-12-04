use atlas_backend::DeviceMemoryBackend;
use atlas_backend::{DeviceMemoryOperation, NumericalPrimitive};
use atlas_backend_cpu::{
    ReferenceDeviceMemory, ReferenceFaultPlan, ReferenceOperation, ReleaseKind,
};
use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_core::*;
use atlas_runtime::*;
mod fixtures {
    include!("../runtime/support/attention.rs");
}
use crate::TEST_LOCK;
use fixtures::*;
#[derive(Default)]
struct Fields(std::collections::BTreeMap<String, String>);
impl tracing::field::Visit for Fields {
    fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
        self.0.insert(field.name().to_owned(), format!("{value:?}"));
    }
    fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
        self.0.insert(field.name().to_owned(), value.to_owned());
    }
}
struct Capture(std::sync::Arc<std::sync::Mutex<Vec<std::collections::BTreeMap<String, String>>>>);
impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for Capture {
    fn on_event(&self, event: &tracing::Event<'_>, _: tracing_subscriber::layer::Context<'_, S>) {
        let mut fields = Fields::default();
        event.record(&mut fields);
        ok(self.0.lock()).push(fields.0);
    }
}
fn capture<T>(body: impl FnOnce() -> T) -> (T, Vec<std::collections::BTreeMap<String, String>>) {
    use tracing_subscriber::layer::SubscriberExt;
    let sink = std::sync::Arc::new(std::sync::Mutex::new(vec![]));
    let subscriber = tracing_subscriber::registry().with(Capture(std::sync::Arc::clone(&sink)));
    let value = tracing::subscriber::with_default(subscriber, body);
    let events = ok(sink.lock()).clone();
    (value, events)
}

#[test]
fn terminal_events_distinguish_token_positions_and_never_report_false_completion() {
    let _guard = ok(TEST_LOCK.lock());
    let backend = ReferenceDeviceMemory::with_reported_capacity(288 + 80 + 512);
    let (_d, mut r) = fixture_with_kv_bytes(80, 512, backend, StoredDType::F32);
    let input = prepare(&mut r);
    let kv = ok(r.create_kv_cache(KvCacheGeometry::new(
        0,
        KvCacheRole::KeyAndValuePlanes,
        2,
        2,
        2,
        StoredDType::F32,
    )));
    let (_, events) = capture(|| {
        for position in [0, 1] {
            let out = match ok(
                r.execute_attention_scheduler_action(SchedulerAction::Execute {
                    operation_index: 1,
                    input: OperationInput::ActivationWithKvCache {
                        execution: context(position),
                        activation: input,
                        kv_cache: kv,
                    },
                }),
            ) {
                SchedulerActionOutcome::Executed { activation, .. } => activation,
                x => panic!("{x:?}"),
            };
            ok(r.evict_activation(out));
        }
    });
    let terminal: Vec<_> = events
        .iter()
        .filter(|e| e.get("message").map(String::as_str) == Some("attention execution finished"))
        .collect();
    assert_eq!(terminal.len(), 2);
    for (event, position) in terminal.iter().zip(["0", "1"]) {
        for (field, value) in [
            ("execution_trace_id", "92"),
            ("token_id", "0"),
            ("operation_index", "1"),
            ("layer", "0"),
            ("token_position", position),
            ("result", "completed"),
        ] {
            assert_eq!(event.get(field).map(String::as_str), Some(value), "{field}");
        }
    }
    let (_d, mut r) = fixture(80, ReferenceFaultPlan::new().fail_release_on_call(8));
    let input = prepare(&mut r);
    let (result, events) = capture(|| run(&mut r, input));
    assert!(result.is_err());
    let terminal: Vec<_> = events
        .iter()
        .filter(|e| e.get("message").map(String::as_str) == Some("attention execution finished"))
        .collect();
    assert_eq!(terminal.len(), 1);
    assert_eq!(
        terminal[0].get("result").map(String::as_str),
        Some("failed")
    );
    assert_eq!(
        terminal[0].get("quarantined_bytes").map(String::as_str),
        Some("16")
    );
    for event in events {
        for key in event.keys() {
            assert!(
                !["prompt", "tensor_contents", "pointer", "checkpoint_path"]
                    .contains(&key.as_str())
            );
        }
    }
}
#[test]
fn exact_prefix_repeats_with_bounded_capacity_and_explicit_eviction() {
    let _guard = ok(TEST_LOCK.lock());
    let (_d, mut r) = fixture(80, ReferenceFaultPlan::new());
    let input = prepare(&mut r);
    for _ in 0..12 {
        let out = match ok(run(&mut r, input)) {
            SchedulerActionOutcome::Executed {
                activation,
                shape,
                byte_len,
                ..
            } => {
                assert_eq!(shape, [1, 4]);
                assert_eq!(byte_len, 16);
                activation
            }
            x => panic!("{x:?}"),
        };
        assert_eq!(read(&r, out), bytes(&[3., 5., 7., 9.]));
        assert_preserved(&r, input);
        assert_eq!(r.activation_store().resident_bytes(), 32);
        assert_eq!(r.activation_store().reserved_bytes(), 0);
        assert_eq!(r.device_store().resident_bytes(), 288);
        ok(r.evict_activation(out));
    }
}
#[test]
fn bf16_weights_produce_exact_f32_prefix_output() {
    let _guard = ok(TEST_LOCK.lock());
    let (_d, mut r) = fixture_with_dtype(
        80,
        ReferenceDeviceMemory::with_reported_capacity(368),
        StoredDType::Bf16,
    );
    let input = prepare(&mut r);
    let output = match ok(run(&mut r, input)) {
        SchedulerActionOutcome::Executed { activation, .. } => activation,
        x => panic!("{x:?}"),
    };
    assert_eq!(read(&r, output), bytes(&[3., 5., 7., 9.]));
    assert_eq!(r.device_store().resident_bytes(), 152);
    assert_eq!(r.activation_store().resident_bytes(), 32);
}
#[test]
fn all_primitive_failures_remove_temporaries_preserve_input_and_weights() {
    let _guard = ok(TEST_LOCK.lock());
    let cases = [
        (NumericalPrimitive::RmsNormalization, 1),
        (NumericalPrimitive::Rotary, 1),
        (NumericalPrimitive::Rotary, 2),
        (NumericalPrimitive::SingleTokenAttention, 1),
        (NumericalPrimitive::Residual, 1),
    ];
    for (primitive, call) in cases {
        let (_d, mut r) = fixture(
            80,
            ReferenceFaultPlan::new().fail_numerical_on_call(primitive, call),
        );
        let input = prepare(&mut r);
        assert!(run(&mut r, input).is_err(), "{primitive:?} {call}");
        assert_preserved(&r, input);
        assert_eq!(r.activation_store().resident_bytes(), 16);
        assert_eq!(r.activation_store().reserved_bytes(), 0);
        assert_eq!(r.device_store().resident_bytes(), 288);
    }
    for call in run_wait_calls() {
        let (_d, mut r) = fixture(80, ReferenceFaultPlan::new().fail_wait_on_call(call));
        let input = prepare(&mut r);
        assert!(run(&mut r, input).is_err(), "wait {call}");
        assert_preserved(&r, input);
        assert_eq!(r.activation_store().resident_bytes(), 16);
        assert_eq!(r.activation_store().reserved_bytes(), 0);
        assert_eq!(r.device_store().resident_bytes(), 288);
    }
}
fn waits_so_far(r: &Runtime<ReferenceDeviceMemory>) -> u64 {
    ok(r.device_memory().probe().events())
        .iter()
        .filter(|event| event.operation() == DeviceMemoryOperation::Synchronize)
        .count() as u64
}
/// The wait indices (counted over every wait of the backend, fixture setup
/// included) that one fault-free `run` issues.
fn run_wait_calls() -> std::ops::RangeInclusive<u64> {
    let (_d, mut r) = fixture(80, ReferenceFaultPlan::new());
    let input = prepare(&mut r);
    let setup = waits_so_far(&r);
    ok(run(&mut r, input));
    let total = waits_so_far(&r);
    assert!(total > setup, "the run issued no wait");
    setup + 1..=total
}
#[test]
fn capacity_and_allocation_failure_never_publish_a_partial_prefix() {
    let _guard = ok(TEST_LOCK.lock());
    for capacity in [16, 32, 48, 64] {
        let (_d, mut r) = fixture(capacity, ReferenceFaultPlan::new());
        let input = prepare(&mut r);
        assert!(run(&mut r, input).is_err());
        assert_eq!(r.activation_store().resident_bytes(), 16);
        assert_eq!(r.activation_store().reserved_bytes(), 0);
        assert_preserved(&r, input);
    }
    // Six tensor allocations and the embedding precede the nine prefix allocations.
    for call in 8..=16 {
        let (_d, mut r) = fixture(80, ReferenceFaultPlan::new().fail_allocate_on_call(call));
        let input = prepare(&mut r);
        assert!(run(&mut r, input).is_err(), "allocation {call}");
        assert_eq!(r.activation_store().resident_bytes(), 16);
        assert_eq!(r.activation_store().reserved_bytes(), 0);
        assert_preserved(&r, input);
    }
}
#[test]
fn failed_intermediate_release_quarantines_without_double_release() {
    let _guard = ok(TEST_LOCK.lock());
    let (_d, mut r) = fixture(96, ReferenceFaultPlan::new().fail_release_on_call(1));
    let input = prepare(&mut r);
    assert!(run(&mut r, input).is_err());
    assert_eq!(r.activation_store().resident_bytes(), 16);
    assert_eq!(r.activation_store().quarantined_bytes(), 16);
    assert_eq!(r.activation_store().reserved_bytes(), 0);
    assert_preserved(&r, input);
    let events = ok(r.device_memory().probe().timeline());
    let mut seen = std::collections::BTreeSet::new();
    for event in events {
        if event.operation() == ReferenceOperation::Memory(DeviceMemoryOperation::Release)
            && event.release_kind() != Some(ReleaseKind::DropFallback)
        {
            assert!(seen.insert(event.allocation()));
        }
    }
}

#[test]
fn projection_failures_preserve_all_valid_residency() {
    let _guard = ok(TEST_LOCK.lock());
    let waits = run_wait_calls();
    let faults = (1..=4)
        .map(|call| ReferenceFaultPlan::new().fail_execute_linear_on_call(call))
        .chain(waits.map(|call| ReferenceFaultPlan::new().fail_wait_on_call(call)));
    for faults in faults {
        let (_d, mut r) = fixture(80, faults);
        let input = prepare(&mut r);
        assert!(run(&mut r, input).is_err());
        assert_eq!(r.activation_store().resident_bytes(), 16);
        assert_eq!(r.activation_store().reserved_bytes(), 0);
        assert_preserved(&r, input);
        assert_eq!(r.device_store().resident_bytes(), 288);
    }
}
#[test]
fn every_retirement_failure_withholds_capacity_and_never_publishes_final_output() {
    let _guard = ok(TEST_LOCK.lock());
    for call in 1..=8 {
        let (_d, mut r) = fixture(80, ReferenceFaultPlan::new().fail_release_on_call(call));
        let input = prepare(&mut r);
        assert!(run(&mut r, input).is_err(), "release {call}");
        assert_eq!(r.activation_store().resident_bytes(), 16);
        assert_eq!(r.activation_store().reserved_bytes(), 0);
        assert_eq!(r.activation_store().quarantined_bytes(), 16);
        assert_preserved(&r, input);
    }
}
#[test]
fn invalid_inputs_are_rejected_before_any_backend_work() {
    let _guard = ok(TEST_LOCK.lock());
    let (_d, mut r) = fixture(80, ReferenceFaultPlan::new());
    let input = prepare(&mut r);
    let before = ok(r.device_memory().probe().timeline()).len();
    let refused = |r: &mut Runtime<ReferenceDeviceMemory>, supplied| {
        r.execute_attention_scheduler_action(SchedulerAction::Execute {
            operation_index: 1,
            input: supplied,
        })
    };
    assert!(matches!(
        refused(
            &mut r,
            OperationInput::Token {
                execution: context(1)
            }
        ),
        Err(RuntimeError::AttentionContract { operation: 1 })
    ));
    assert!(matches!(
        refused(
            &mut r,
            OperationInput::Activation {
                execution: context(0),
                activation: ActivationId::new(u64::MAX)
            }
        ),
        Err(RuntimeError::AttentionContract { operation: 1 })
    ));
    match refused(
        &mut r,
        OperationInput::Activation {
            execution: context(1),
            activation: input,
        },
    ) {
        Err(RuntimeError::KvAttention(error)) => assert!(matches!(
            *error,
            KvAttentionError::CacheRequired {
                operation: 1,
                position: 1
            }
        )),
        other => panic!("expected CacheRequired, got {other:?}"),
    }
    match refused(
        &mut r,
        OperationInput::ActivationWithKvCache {
            execution: context(16_777_217),
            activation: input,
            kv_cache: KvCacheId::new(0),
        },
    ) {
        Err(RuntimeError::AttentionBackend {
            operation: 1,
            source,
            ..
        }) => assert!(
            format!("{source:?}").contains("Position"),
            "unexpected source {source:?}"
        ),
        other => panic!("expected the rotary position guard, got {other:?}"),
    }
    assert_eq!(ok(r.device_memory().probe().timeline()).len(), before);
    assert_preserved(&r, input);
    assert!(matches!(
        r.execute_scheduler_action(SchedulerAction::Execute {
            operation_index: 1,
            input: OperationInput::Activation {
                execution: context(1),
                activation: input
            }
        }),
        Err(RuntimeError::AttentionExecutionBackendRequired { operation: 1 })
    ));
}
#[test]
fn shutdown_after_prefix_releases_all_live_owners_once() {
    let _guard = ok(TEST_LOCK.lock());
    let (_d, mut r) = fixture(80, ReferenceFaultPlan::new());
    let input = prepare(&mut r);
    ok(run(&mut r, input));
    let probe = r.device_memory().probe();
    drop(r);
    let events = ok(probe.timeline());
    let mut allocated = std::collections::BTreeSet::new();
    let mut released = std::collections::BTreeSet::new();
    for event in events {
        match event.operation() {
            ReferenceOperation::Memory(DeviceMemoryOperation::Allocate) => {
                allocated.insert(event.allocation());
            }
            ReferenceOperation::Memory(DeviceMemoryOperation::Release) => {
                assert_ne!(event.release_kind(), Some(ReleaseKind::DropFallback));
                assert!(released.insert(event.allocation()));
            }
            _ => {}
        }
    }
    assert_eq!(allocated, released);
}
#[test]
fn shutdown_failure_uses_one_fallback_and_continues_releasing_other_owners() {
    let _guard = ok(TEST_LOCK.lock());
    let (_d, mut r) = fixture(80, ReferenceFaultPlan::new().fail_release_on_call(9));
    let input = prepare(&mut r);
    ok(run(&mut r, input));
    let probe = r.device_memory().probe();
    drop(r);
    let events = ok(probe.timeline());
    let releases: Vec<_> = events
        .iter()
        .filter(|e| e.operation() == ReferenceOperation::Memory(DeviceMemoryOperation::Release))
        .collect();
    assert_eq!(
        releases
            .iter()
            .filter(|e| e.release_kind() == Some(ReleaseKind::DropFallback))
            .count(),
        1
    );
    assert_eq!(
        releases
            .iter()
            .filter(|e| e.outcome() == atlas_backend_cpu::DeviceMemoryOutcome::Failed)
            .count(),
        1
    );
    assert_eq!(releases.len(), 17);
}
#[cfg(feature = "rocm")]
#[test]
#[ignore = "requires accessible ROCm hardware and /dev/kfd"]
fn rocm_whole_prefix_matches_cpu_and_retains_only_input_and_final_output() {
    let _guard = ok(TEST_LOCK.lock());
    use atlas_backend::{DeviceDiscovery, DeviceId, DeviceSelection, select_device};
    use atlas_backend_rocm::{RocmBackend, RocmDeviceMemory};
    let ordinal = std::env::var("ATLAS_ROCM_TEST_ORDINAL")
        .map(|s| ok(s.parse()))
        .unwrap_or(0);
    let devices = ok(RocmBackend::new().enumerate_devices());
    let device = ok(select_device(
        &devices,
        DeviceSelection::Exact(DeviceId::new(atlas_backend_rocm::ROCM_BACKEND, ordinal)),
    ));
    println!(
        "Atlas DeviceId={:?} ROCm ordinal={} device={} architecture={}",
        device.id(),
        ordinal,
        device.name(),
        device.architecture().unwrap_or("unknown")
    );
    for dtype in [StoredDType::F32, StoredDType::Bf16] {
        let (_cpu_dir, mut cpu) = fixture_with_dtype(
            80,
            ReferenceDeviceMemory::with_reported_capacity(368),
            dtype,
        );
        let ci = prepare(&mut cpu);
        let co = match ok(run(&mut cpu, ci)) {
            SchedulerActionOutcome::Executed { activation, .. } => activation,
            x => panic!("{x:?}"),
        };
        let expected = read(&cpu, co);
        let started = std::time::Instant::now();
        let (_gpu_dir, mut gpu) =
            fixture_with_dtype(80, ok(RocmDeviceMemory::open(device.clone())), dtype);
        let gi = prepare(&mut gpu);
        let go = match ok(run(&mut gpu, gi)) {
            SchedulerActionOutcome::Executed { activation, .. } => activation,
            x => panic!("{x:?}"),
        };
        let a = gpu.activation_store().activation(go).expect("output");
        let actual = ok(gpu.device_memory().read_allocation_bytes(
            a.allocations()[a.span().allocation_index()].allocation(),
            a.span().offset(),
            a.span().length(),
        ));
        for (a, b) in actual
            .as_chunks::<4>()
            .0
            .iter()
            .zip(expected.as_chunks::<4>().0.iter())
        {
            let a = f32::from_le_bytes(*a);
            let b = f32::from_le_bytes(*b);
            assert!((a - b).abs() <= 2e-6 * (1. + b.abs()), "{a} vs {b}");
        }
        assert_eq!(gpu.activation_store().resident_bytes(), 32);
        assert_eq!(gpu.activation_store().reserved_bytes(), 0);
        assert_eq!(gpu.activation_store().quarantined_bytes(), 0);
        ok(gpu.evict_activation(go));
        ok(gpu.evict_activation(gi));
        let weight_bytes = if dtype == StoredDType::F32 { 288 } else { 152 };
        println!(
            "attention prefix dtype={dtype:?} checkpoint_bytes={weight_bytes} h2d_bytes={weight_bytes} activation_bytes_produced=160 peak_activation_capacity=80 elapsed_us={}",
            started.elapsed().as_micros()
        );
    }
}

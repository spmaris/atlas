use atlas_backend::{
    BackendKind, DeviceDiscovery, DeviceId, DeviceMemoryBackend, DeviceSelection,
    EmbeddingExecutionBackend, LinearExecutionBackend, ResidualExecutionBackend,
    RmsNormalizationExecutionBackend, RotaryExecutionBackend, SingleTokenAttentionExecutionBackend,
    select_device,
};
use atlas_backend_cpu::{ReferenceDeviceMemory, ReferenceFaultPlan};
use atlas_backend_rocm::{RocmBackend, RocmDeviceMemory};
use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_core::*;
use atlas_runtime::*;
#[allow(dead_code, reason = "the shared support file is included whole")]
mod fixtures {
    include!("../runtime/support/attention.rs");
}
use fixtures::*;

const ACTIVATIONS: u64 = 160;
const KV_BYTES: u64 = 512;
const TOKENS: u64 = 3;

fn outputs<B: PrefixBackend>(
    mut r: Runtime<B>,
    read_bytes: impl Fn(&Runtime<B>, ActivationId) -> Vec<u8>,
) -> Vec<Vec<f32>> {
    let mut input = prepare(&mut r);
    let kv = ok(r.create_kv_cache(KvCacheGeometry::new(
        0,
        KvCacheRole::KeyAndValuePlanes,
        TOKENS,
        2,
        2,
        StoredDType::F32,
    )));
    let mut all = vec![];
    for position in 0..TOKENS {
        let outcome = ok(
            r.execute_attention_scheduler_action(SchedulerAction::Execute {
                operation_index: 1,
                input: OperationInput::ActivationWithKvCache {
                    execution: context(position),
                    activation: input,
                    kv_cache: kv,
                },
            }),
        );
        let SchedulerActionOutcome::Executed { activation, .. } = outcome else {
            panic!("unexpected outcome {outcome:?}");
        };
        all.push(
            read_bytes(&r, activation)
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
        );
        if position > 0 {
            ok(r.evict_activation(input));
        }
        input = activation;
    }
    all
}

#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn rocm_cached_attention_sequence_matches_the_cpu_runtime() {
    let ordinal = std::env::var("ATLAS_ROCM_TEST_ORDINAL")
        .map(|s| ok(s.parse()))
        .unwrap_or(0);
    let devices = ok(RocmBackend::new().enumerate_devices());
    let device = ok(select_device(
        &devices,
        DeviceSelection::Exact(DeviceId::new(BackendKind::Rocm, ordinal)),
    ));
    let (_cpu_dir, cpu_runtime) = fixture_with_kv_bytes(
        ACTIVATIONS,
        KV_BYTES,
        ReferenceDeviceMemory::with_reported_capacity_and_fault_plan(
            288 + ACTIVATIONS + KV_BYTES,
            ReferenceFaultPlan::new(),
        ),
        StoredDType::F32,
    );
    let expected = outputs(cpu_runtime, read);
    let (_gpu_dir, gpu_runtime) = fixture_with_kv_bytes(
        ACTIVATIONS,
        KV_BYTES,
        ok(RocmDeviceMemory::open(device)),
        StoredDType::F32,
    );
    let actual = outputs(gpu_runtime, |r, id| {
        let a = r.activation_store().activation(id).expect("activation");
        ok(r.device_memory().read_allocation_bytes(
            a.allocations()[a.span().allocation_index()].allocation(),
            a.span().offset(),
            a.span().length(),
        ))
    });
    assert_eq!(actual.len(), TOKENS as usize);
    let mut compared = 0;
    for (token, (a, e)) in actual.iter().zip(&expected).enumerate() {
        assert_eq!(a.len(), e.len());
        for (x, y) in a.iter().zip(e) {
            // NaN fails: only a true `<=` passes.
            assert!(
                (x - y).abs() <= 1e-5 * (1.0 + y.abs()),
                "token {token}: {x} vs {y}"
            );
            compared += 1;
        }
    }
    assert_eq!(compared, TOKENS as usize * 4);
}

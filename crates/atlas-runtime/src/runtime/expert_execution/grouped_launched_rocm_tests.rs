//! On the card: an expert whose grouped launches are still queued leaves the
//! device, and the next expert is copied into its allocations.

use std::time::Instant;

use atlas_backend::{
    DeviceAllocationView, DeviceAllocationViewMut, DeviceDiscovery, DeviceId, DeviceMemoryBackend,
    DeviceSelection, ScaleExecutionBackend, select_device,
};
use atlas_backend_rocm::{ROCM_BACKEND, RocmAllocation, RocmBackend, RocmDeviceMemory};
use atlas_core::{ExecutionContext, ExecutionTraceId, TokenId, TokenPosition};
use atlas_testkit::ok;

use super::grouped_buffers::{GroupShape, SliceBuffers};
use super::grouped_tests::{AMPLE, DEFERRED};
use super::*;
use crate::WeightEvictionPolicy;
use crate::runtime::weight_eviction::Tier;
use crate::runtime::weight_eviction::kept_tests::Tiny;

type Card = Runtime<RocmDeviceMemory>;

/// Scaled between two other buffers `QUEUED` times ahead of the expert.
const BUSY_BYTES: u64 = 256 << 20;
const QUEUED: usize = 200;
const ROUNDS: usize = 20;
const ROWS: usize = 3;

fn card() -> RocmDeviceMemory {
    let ordinal = std::env::var("ATLAS_ROCM_TEST_ORDINAL")
        .map(|s| ok(s.parse()))
        .unwrap_or(0);
    let device = ok(select_device(
        &ok(RocmBackend::new().enumerate_devices()),
        DeviceSelection::Exact(DeviceId::new(ROCM_BACKEND, ordinal)),
    ));
    ok(RocmDeviceMemory::open(device))
}

fn context() -> ExecutionContext {
    ExecutionContext::new(
        ExecutionTraceId::new(1),
        TokenId::new(3),
        TokenPosition::new(0),
    )
}

fn stage(runtime: &mut Card, tier: Tier, group: WeightGroupId) {
    let mut measured = crate::PreparationMeasurements::default();
    ok(runtime.ensure_weight_group(tier, group, 0, context(), &mut measured));
}

fn launch_busy(runtime: &mut Card, source: &RocmAllocation, output: &mut RocmAllocation) {
    for _ in 0..QUEUED {
        ok(runtime.device_memory.execute_scale(
            ok(DeviceAllocationView::new(source, 0, BUSY_BYTES)),
            BUSY_BYTES / 4,
            1.0,
            ok(DeviceAllocationViewMut::new(output, 0, BUSY_BYTES)),
        ));
    }
}

/// Input rows of different values, quantized if the plan quantizes, and the
/// buffers of a slice.
fn slice(runtime: &mut Card, at: (usize, ExecutionContext), shape: GroupShape) -> SliceBuffers {
    let (mut owned, mut m) = (Vec::new(), ExpertMeasurements::default());
    let values = ROWS as u64 * shape.hidden;
    let input = ok(runtime.allocate_values(at, Some(values), &mut owned, &mut m));
    let bytes: Vec<u8> = (0..values)
        .flat_map(|index| (((index * 37 + 11) % 101) as f32 / 50.0 - 1.0).to_le_bytes())
        .collect();
    let memory = &mut runtime.device_memory;
    ok(ok(runtime.activation_store.write_in_place(
        input,
        |_, allocation, span| {
            memory.populate_device_allocation_from_host(allocation, span.offset(), &bytes)
        },
    )));
    let input = match shape.block {
        Some(block) => {
            let width = Some(values + values / block);
            let quantized = ok(runtime.allocate_values(at, width, &mut owned, &mut m));
            ok(runtime.quantize_block(at.0, shape, input, values, quantized, &mut m));
            quantized
        }
        None => input,
    };
    let buffers = ok(runtime.allocate_slice(at, shape, input, ROWS, &mut owned, &mut m));
    ok(runtime.device_memory.wait());
    buffers
}

/// Launches `group` over all rows; the sums become its contribution alone.
fn launch(runtime: &mut Card, op: usize, group: WeightGroupId, buffers: &SliceBuffers) {
    let picks: Vec<_> = (0..ROWS as u32).map(|row| (row, Some(0.5))).collect();
    let mut m = ExpertMeasurements::default();
    match runtime.run_expert((op, group), buffers, &picks, &mut [false; ROWS], &mut m) {
        Ok(()) => {}
        Err((row, error)) => panic!("row {row}: {error}"),
    }
}

fn sums(runtime: &mut Card, buffers: &SliceBuffers) -> Vec<u8> {
    ok(runtime.device_memory.wait());
    let Some(sums) = runtime.activation_store.activation(buffers.sums) else {
        panic!("the sums are gone");
    };
    let allocation = sums.allocations()[0].allocation();
    let length = ROWS as u64 * buffers.shape.hidden * 4;
    ok(runtime
        .device_memory
        .read_allocation_bytes(allocation, 0, length))
}

/// Launches expert A behind queued work and stages B into A's allocations.
/// Returns per round whether A's sums are those of a run with a wait.
fn rounds(tiny: &Tiny, mark: bool) -> Vec<bool> {
    let policy = WeightEvictionPolicy::LeastRecentlyUsed;
    let probe = tiny.open_on(card(), [AMPLE, AMPLE], 1 << 24, policy);
    let operations = probe.plan().operations().iter().enumerate();
    let routed = operations.filter_map(|(op, one)| Some((op, one.routed_weight_groups()?)));
    let (op, experts) = match routed.map(|(op, r)| (op, r.candidates())).next() {
        Some((op, candidates)) => (op, candidates.take(2).collect::<Vec<_>>()),
        None => panic!("no routed operation"),
    };
    let (a, b) = (experts[0], experts[1]);
    let bytes = probe.weights.expected_groups[&a].byte_len;
    drop(probe);

    let mut runtime = tiny
        .open_on(card(), [AMPLE, bytes], 1 << 24, policy)
        .with_stage_synchronization(DEFERRED);
    let plan = runtime.plan().operations()[op].expert_execution();
    let shape = match plan.and_then(|plan| GroupShape::new(plan, runtime.qat_mode())) {
        Some(value) => value,
        None => panic!("the plan has no grouped form"),
    };
    stage(&mut runtime, Tier::Host, a);
    stage(&mut runtime, Tier::Host, b);
    let buffers = slice(&mut runtime, (op, context()), shape);
    let alone = [a, b].map(|group| {
        stage(&mut runtime, Tier::Device, group);
        launch(&mut runtime, op, group, &buffers);
        sums(&mut runtime, &buffers)
    });
    assert_ne!(alone[0], alone[1], "the experts cannot be told apart");

    let source = ok(runtime.device_memory.allocate_device_bytes(BUSY_BYTES));
    let mut output = ok(runtime.device_memory.allocate_device_bytes(BUSY_BYTES));
    launch_busy(&mut runtime, &source, &mut output);
    ok(runtime.device_memory.wait());
    let started = Instant::now();
    launch_busy(&mut runtime, &source, &mut output);
    ok(runtime.device_memory.wait());
    let busy_time = started.elapsed();

    runtime.stage_sync.never_marked = !mark;
    let mut results = Vec::new();
    for _ in 0..ROUNDS {
        runtime.open_token_deferral();
        stage(&mut runtime, Tier::Device, a);
        ok(runtime.device_memory.wait());
        // As in a slice: the launches of an expert are not waited for.
        runtime.open_expert_deferral();
        let launching = Instant::now();
        launch_busy(&mut runtime, &source, &mut output);
        launch(&mut runtime, op, a, &buffers);
        let launched = launching.elapsed();
        assert!(
            busy_time >= 5 * launched,
            "launching took {launched:?}, the queued work only {busy_time:?}"
        );
        let staging = Instant::now();
        stage(&mut runtime, Tier::Device, b);
        let staged = staging.elapsed();
        assert!(
            runtime.device_store().group(a).is_none(),
            "A is still there"
        );
        if !mark {
            assert!(
                busy_time >= 5 * staged,
                "staging took {staged:?}, the queued work only {busy_time:?}"
            );
        }
        results.push(sums(&mut runtime, &buffers) == alone[0]);
        runtime.close_expert_deferral();
        let _ = runtime.close_token_deferral();
    }
    results
}

#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn rocm_a_launched_expert_keeps_its_bytes_until_its_grouped_kernels_ran() {
    for tiny in Tiny::all() {
        assert_eq!(rounds(&tiny, true), [true; ROUNDS], "{}", tiny.name());
    }
}

/// The control of the test above: without the mark nothing waits, and the
/// queued kernels multiply with B's bytes.
#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn rocm_an_unrecorded_grouped_launch_reads_the_next_experts_bytes() {
    for tiny in Tiny::all() {
        assert_eq!(rounds(&tiny, false), [false; ROUNDS], "{}", tiny.name());
    }
}

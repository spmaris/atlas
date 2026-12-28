//! On the card: an expert whose kernel is still queued is evicted and its
//! allocations are refilled for the next one. All launches are the scale kernel
//! with factor 1, which writes its input's bits.

use std::time::Instant;

use atlas_backend::{
    DeviceAllocationView, DeviceAllocationViewMut, DeviceDiscovery, DeviceId, DeviceMemoryBackend,
    DeviceSelection, ScaleExecutionBackend, select_device,
};
use atlas_backend_rocm::{ROCM_BACKEND, RocmAllocation, RocmBackend, RocmDeviceMemory};
use atlas_testkit::ok;

use super::launched_weights_tests::{Call, Recording, card_config, stage, synthetic_runtime};
use super::weight_eviction::Tier;
use super::*;

type Card = Runtime<Recording<RocmDeviceMemory>>;

/// Three tensors of 1024 by 1024 F32 values.
const EXPERT_BYTES: u64 = 3 * 1024 * 1024 * 4;
/// Scaled between two other buffers `QUEUED` times ahead of the launch that
/// reads the victim; the idle upload of one expert is far shorter.
const BUSY_BYTES: u64 = 256 << 20;
const QUEUED: usize = 200;
const ROUNDS: usize = 20;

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

/// Launches the scale kernel with factor 1 over `length` bytes.
fn launch_scale(
    memory: &mut RocmDeviceMemory,
    source: &RocmAllocation,
    output: &mut RocmAllocation,
    length: u64,
) {
    ok(memory.execute_scale(
        ok(DeviceAllocationView::new(source, 0, length)),
        length / 4,
        1.0,
        ok(DeviceAllocationViewMut::new(output, 0, length)),
    ));
}

/// Launches one read per tensor of `group` into `outputs`.
fn launch_reads(runtime: &mut Card, group: WeightGroupId, outputs: &mut [RocmAllocation]) {
    let Some(stored) = runtime.weights.device_store.group(group) else {
        panic!("group {group:?} is not on the device");
    };
    for (tensor, output) in stored.tensors().zip(outputs) {
        let source = stored.allocations()[tensor.span.allocation_index()].allocation();
        let memory = &mut runtime.device_memory.inner;
        launch_scale(memory, source, output, tensor.byte_len);
    }
}

fn launch_busy(
    memory: &mut RocmDeviceMemory,
    source: &RocmAllocation,
    output: &mut RocmAllocation,
) {
    for _ in 0..QUEUED {
        launch_scale(memory, source, output, BUSY_BYTES);
    }
}

/// Whether every output holds the host bytes of its tensor of `group`.
fn holds(runtime: &Card, group: WeightGroupId, outputs: &[RocmAllocation]) -> bool {
    let Some(stored) = runtime.weights.host_store.group(group) else {
        panic!("group {group:?} is not on the host");
    };
    stored.tensors().zip(outputs).all(|(tensor, output)| {
        let bytes = tensor.bytes();
        let copied =
            ok(runtime
                .device_memory
                .inner
                .read_allocation_bytes(output, 0, output.byte_len()));
        copied == bytes
    })
}

/// Stages A, queues work, launches a read of A, then stages B into A's
/// allocations and launches a read of B. Returns whether A's and B's outputs
/// hold their own bytes, per round.
fn rounds(mark: bool) -> Vec<(bool, bool)> {
    let (_directory, mut runtime, experts) =
        synthetic_runtime(&card_config(), EXPERT_BYTES, Recording::new(card()));
    let (a, b) = (experts[0], experts[1]);
    ok(stage(&mut runtime, Tier::Host, a));
    ok(stage(&mut runtime, Tier::Host, b));
    let memory = &mut runtime.device_memory.inner;
    let tensor = EXPERT_BYTES / 3;
    let mut outputs = || {
        (0..3)
            .map(|_| ok(memory.allocate_device_bytes(tensor)))
            .collect::<Vec<_>>()
    };
    let (mut a_out, mut b_out) = (outputs(), outputs());
    let busy_source = ok(memory.allocate_device_bytes(BUSY_BYTES));
    let mut busy = ok(memory.allocate_device_bytes(BUSY_BYTES));
    // How long the queued work takes, after a first run that loads the kernel.
    launch_busy(memory, &busy_source, &mut busy);
    ok(memory.wait());
    let started = Instant::now();
    launch_busy(memory, &busy_source, &mut busy);
    ok(memory.wait());
    let busy_time = started.elapsed();
    let mut results = Vec::new();
    for _ in 0..ROUNDS {
        runtime.open_token_deferral();
        ok(stage(&mut runtime, Tier::Device, a));
        ok(runtime.device_memory.inner.wait());
        launch_busy(&mut runtime.device_memory.inner, &busy_source, &mut busy);
        launch_reads(&mut runtime, a, &mut a_out);
        if mark {
            runtime.mark_weight_group_launched(a);
        }
        runtime.device_memory.calls.clear();
        let staging = Instant::now();
        ok(stage(&mut runtime, Tier::Device, b));
        let staged = staging.elapsed();
        assert!(
            !runtime.device_memory.calls.contains(&Call::Allocate),
            "B did not take A's spares"
        );
        // Without the wait, the read of A is still queued when B is uploaded.
        if !mark {
            assert!(
                busy_time >= 5 * staged,
                "staging took {staged:?}, the queued work only {busy_time:?}"
            );
        }
        launch_reads(&mut runtime, b, &mut b_out);
        ok(runtime.device_memory.inner.wait());
        results.push((holds(&runtime, a, &a_out), holds(&runtime, b, &b_out)));
        let _ = runtime.close_token_deferral();
    }
    results
}

#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn rocm_a_launched_expert_keeps_its_bytes_until_its_kernel_ran() {
    assert_eq!(rounds(true), [(true, true); ROUNDS]);
}

/// The control of the test above: without the mark nothing waits, and the
/// queued read of A sees B's bytes.
#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn rocm_an_unrecorded_launch_reads_the_next_experts_bytes() {
    assert_eq!(rounds(false), [(false, true); ROUNDS]);
}

use std::time::Instant;

use atlas_backend::*;
use atlas_backend_rocm::*;
use atlas_testkit::ok;

const ROUNDS: usize = 2_000;
const BUSY_BYTES: u64 = 64 << 20;
const QUEUED: usize = 8;

#[test]
#[ignore = "requires accessible ROCm ordinal and /dev/kfd"]
fn rocm_a_launch_after_ordering_reads_every_byte_of_an_idle_copy() {
    let ordinal = std::env::var("ATLAS_ROCM_TEST_ORDINAL")
        .map(|s| ok(s.parse()))
        .unwrap_or(0);
    let device = ok(select_device(
        &ok(RocmBackend::new().enumerate_devices()),
        DeviceSelection::Exact(DeviceId::new(ROCM_BACKEND, ordinal)),
    ));
    let mut gpu = ok(RocmDeviceMemory::open(device));
    // Below and above the length that the other upload stages.
    let lengths = [4_099_u64, 256 << 10, (1 << 20) + 13];
    let busy_source = ok(gpu.allocate_device_bytes(BUSY_BYTES));
    let mut busy = ok(gpu.allocate_device_bytes(BUSY_BYTES));
    let mut buffers: Vec<_> = lengths
        .iter()
        .map(|&length| {
            (
                ok(gpu.allocate_device_bytes(length)),
                ok(gpu.allocate_device_bytes(length)),
            )
        })
        .collect();
    for round in 0..ROUNDS {
        let at = round % lengths.len();
        let length = lengths[at];
        let (reused, output) = &mut buffers[at];
        let data: Vec<u8> = (0..length)
            .map(|i| (i.wrapping_mul(31).wrapping_add(round as u64 * 7) % 251) as u8)
            .collect();
        for _ in 0..QUEUED {
            ok(gpu.execute_device_copy(
                ok(DeviceAllocationView::new(&busy_source, 0, BUSY_BYTES)),
                ok(DeviceAllocationViewMut::new(&mut busy, 0, BUSY_BYTES)),
            ));
        }
        ok(gpu.populate_idle_allocation_from_host(reused, 0, &data));
        ok(gpu.order_launches_after_copies());
        ok(gpu.execute_device_copy(
            ok(DeviceAllocationView::new(reused, 0, length)),
            ok(DeviceAllocationViewMut::new(output, 0, length)),
        ));
        ok(gpu.wait());
        let read = ok(gpu.read_allocation_bytes(output, 0, length));
        assert!(read == data, "round {round}, {length} bytes");
    }
}

/// Small, so that the old content of the refilled buffer stays in the card's
/// last-level cache while this work runs.
const KERNEL_BUSY_BYTES: u64 = 8 << 20;
const KERNELS_QUEUED: usize = 300;
/// Below, at and above the length up to which the other upload stages; the
/// last is the length of a DeepSeek V4.1 expert tensor.
const WORD_LENGTHS: [u64; 5] = [
    4_096,
    256 << 10,
    (256 << 10) + 16,
    (1 << 20) + 16,
    5_898_240,
];

/// Normal `f32` values in [1, 2). Every word differs between two `refill`
/// numbers less than 2^23 apart.
fn words(length: u64, refill: usize) -> Vec<u8> {
    (0..(length / 4) as u32)
        .flat_map(|i| {
            let mantissa = i.wrapping_mul(31).wrapping_add(refill as u32) & 0x007f_ffff;
            (0x3f80_0000 | mantissa).to_le_bytes()
        })
        .collect()
}

/// Launches the scale kernel with factor 1, which writes its input's bits.
fn launch_scale(
    gpu: &mut RocmDeviceMemory,
    source: &RocmAllocation,
    output: &mut RocmAllocation,
    length: u64,
) {
    ok(gpu.execute_scale(
        ok(DeviceAllocationView::new(source, 0, length)),
        length / 4,
        1.0,
        ok(DeviceAllocationViewMut::new(output, 0, length)),
    ));
}

fn launch_busy(gpu: &mut RocmDeviceMemory, source: &RocmAllocation, output: &mut RocmAllocation) {
    for _ in 0..KERNELS_QUEUED {
        launch_scale(gpu, source, output, KERNEL_BUSY_BYTES);
    }
}

#[test]
#[ignore = "requires accessible ROCm ordinal and /dev/kfd"]
fn rocm_a_kernel_after_ordering_reads_every_word_of_an_idle_copy() {
    let ordinal = std::env::var("ATLAS_ROCM_TEST_ORDINAL")
        .map(|s| ok(s.parse()))
        .unwrap_or(0);
    let device = ok(select_device(
        &ok(RocmBackend::new().enumerate_devices()),
        DeviceSelection::Exact(DeviceId::new(ROCM_BACKEND, ordinal)),
    ));
    let mut gpu = ok(RocmDeviceMemory::open(device));
    let busy_source = ok(gpu.allocate_device_bytes(KERNEL_BUSY_BYTES));
    let mut busy = ok(gpu.allocate_device_bytes(KERNEL_BUSY_BYTES));
    let mut buffers = Vec::new();
    for (at, &length) in WORD_LENGTHS.iter().enumerate() {
        let mut reused = ok(gpu.allocate_device_bytes(length));
        ok(gpu.populate_device_allocation_from_host(&mut reused, 0, &words(length, at)));
        buffers.push((reused, ok(gpu.allocate_device_bytes(length))));
    }
    ok(gpu.wait());
    // How long the queued work takes, after a first run that loads the kernel.
    launch_busy(&mut gpu, &busy_source, &mut busy);
    ok(gpu.wait());
    let started = Instant::now();
    launch_busy(&mut gpu, &busy_source, &mut busy);
    ok(gpu.wait());
    let busy_time = started.elapsed();
    let mut beside = 0;
    for round in 0..ROUNDS {
        let at = round % WORD_LENGTHS.len();
        let length = WORD_LENGTHS[at];
        let (reused, output) = &mut buffers[at];
        // The previous refill of this buffer was `WORD_LENGTHS.len()` lower.
        let data = words(length, round + WORD_LENGTHS.len());
        // A kernel reads the old content; it has finished before the refill.
        launch_scale(&mut gpu, reused, output, length);
        ok(gpu.wait());
        let started = Instant::now();
        launch_busy(&mut gpu, &busy_source, &mut busy);
        ok(gpu.populate_idle_allocation_from_host(reused, 0, &data));
        beside += usize::from(started.elapsed() < busy_time);
        ok(gpu.order_launches_after_copies());
        launch_scale(&mut gpu, reused, output, length);
        ok(gpu.wait());
        let read = ok(gpu.read_allocation_bytes(output, 0, length));
        assert!(read == data, "round {round}, {length} bytes");
    }
    assert!(
        beside >= ROUNDS / 2,
        "the copy returned beside running kernels in only {beside} rounds of {ROUNDS}"
    );
}

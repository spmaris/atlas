//! The 4-bit expert product alone at the real expert shapes on ROCm. Ignored
//! by default; run in release with `--nocapture`.

use std::time::Instant;

use atlas_backend::{
    BlockScaledE2m1LinearBackend, DeviceAllocation, DeviceAllocationView, DeviceAllocationViewMut,
    DeviceDiscovery, DeviceId, DeviceMemoryBackend, DeviceSelection, select_device,
};
use atlas_backend_rocm::{RocmBackend, RocmDeviceMemory};
use atlas_core::ActivationPrecision;
use atlas_testkit::ok;

const SHAPES: [(&str, u64, u64); 2] = [
    ("gate/up half 2048->1024", 2048, 1024),
    ("down 512->2048", 512, 2048),
];
const ITERATIONS: u32 = 200;
const WARMUP: u32 = 2000;

#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd; run in release with --nocapture"]
fn block_scaled_e2m1_microbench_rocm() {
    let devices = ok(RocmBackend::new().enumerate_devices());
    let device = ok(select_device(
        &devices,
        DeviceSelection::Exact(DeviceId::new(atlas_backend_rocm::ROCM_BACKEND, 0)),
    ));
    let mut memory = ok(RocmDeviceMemory::open(device));
    println!(
        "{:<26} {:>6} {:>12} {:>9} {:>14} {:>9}",
        "shape", "iters", "us/call sync", "GB/s", "us/call batched", "GB/s"
    );
    for (name, cols, rows) in SHAPES {
        let weight_bytes = rows * cols / 2 + rows * cols / 16;
        let mut upload = |bytes: Vec<u8>| {
            let mut a = ok(memory.allocate_device_bytes(bytes.len() as u64));
            ok(memory.populate_device_allocation_from_host(&mut a, 0, &bytes));
            a
        };
        let x = upload(
            (0..cols)
                .flat_map(|i| (0.5 + (i % 64) as f32 / 128.0).to_le_bytes())
                .collect(),
        );
        let codes = upload((0..rows * cols / 2).map(|i| (i * 7 + 3) as u8).collect());
        let scales = upload(
            (0..rows * cols / 16)
                .map(|i| 0x20 + (i % 16) as u8)
                .collect(),
        );
        let ts = upload(0.5_f32.to_le_bytes().to_vec());
        let mut y = ok(memory.allocate_device_bytes(rows * 4));
        ok(memory.wait());
        let mut run = |memory: &mut RocmDeviceMemory| {
            let out = ok(DeviceAllocationViewMut::new(&mut y, 0, rows * 4));
            ok(memory.execute_block_scaled_e2m1_linear(
                view(&x),
                view(&codes),
                view(&scales),
                view(&ts),
                cols,
                rows,
                ActivationPrecision::Bf16,
                out,
            ));
        };
        // Warm-up so the GPU clocks have ramped before the timed calls.
        for _ in 0..WARMUP {
            run(&mut memory);
        }
        ok(memory.wait());
        let started = Instant::now();
        for _ in 0..ITERATIONS {
            run(&mut memory);
            ok(memory.wait());
        }
        let synced = started.elapsed().as_secs_f64() / f64::from(ITERATIONS);
        let started = Instant::now();
        for _ in 0..ITERATIONS {
            run(&mut memory);
        }
        ok(memory.wait());
        let batched = started.elapsed().as_secs_f64() / f64::from(ITERATIONS);
        println!(
            "{name:<26} {ITERATIONS:>6} {:>12.1} {:>9.1} {:>14.1} {:>9.1}",
            synced * 1e6,
            weight_bytes as f64 / synced / 1e9,
            batched * 1e6,
            weight_bytes as f64 / batched / 1e9
        );
        for mut a in [x, codes, scales, ts, y] {
            ok(memory.release_device_allocation(&mut a));
        }
    }
}

fn view<A: DeviceAllocation>(a: &A) -> DeviceAllocationView<'_, A> {
    ok(DeviceAllocationView::new(a, 0, a.byte_len()))
}

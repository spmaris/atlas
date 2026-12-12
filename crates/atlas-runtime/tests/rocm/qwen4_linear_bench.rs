//! The sequential-linear kernel on ROCm: bit-equality against the CPU
//! reference (both stored dtypes, both rounding modes, odd and unaligned
//! shapes) and a microbench at the real Qwen4 shapes. Ignored by default; run
//! in release with `--nocapture`.

use std::time::Instant;

use atlas_backend::{
    BackendError, DeviceAllocationView, DeviceAllocationViewMut, DeviceDiscovery, DeviceId,
    DeviceMemoryBackend, DeviceSelection, HyperInject, LowRankHyperConnectionExecutionBackend,
    LowRankHyperGeometry, LowRankHyperWeights, SequentialLinearExecutionBackend, select_device,
};
use atlas_backend_cpu::ReferenceDeviceMemory;
use atlas_backend_rocm::{RocmBackend, RocmDeviceMemory};
use atlas_core::{ActivationPrecision, StoredDType};
use atlas_testkit::ok;

/// (label, columns, rows) with the number of calls per Qwen4 token.
const SHAPES: [(&str, u64, u64); 9] = [
    ("2048->512 (100/token)", 2048, 512),
    ("2048->32 (60)", 2048, 32),
    ("512->2048 (40)", 512, 2048),
    ("4096->2048 (40)", 4096, 2048),
    ("2048->8192 (40)", 2048, 8192),
    ("2048->256 (40)", 2048, 256),
    ("2048->1 (40)", 2048, 1),
    ("2048->4096 (30)", 2048, 4096),
    ("lm_head 2048->248320 (1)", 2048, 248_320),
];
/// Weight bytes cycled through per shape so repeated calls miss the caches.
const CYCLE_BYTES: u64 = 512 << 20;

trait Readback: SequentialLinearExecutionBackend {
    fn read(&self, a: &Self::Allocation, length: u64) -> Result<Vec<u8>, BackendError>;
}

impl Readback for ReferenceDeviceMemory {
    fn read(&self, a: &Self::Allocation, length: u64) -> Result<Vec<u8>, BackendError> {
        self.read_allocation_bytes(a, 0, length)
    }
}

impl Readback for RocmDeviceMemory {
    fn read(&self, a: &Self::Allocation, length: u64) -> Result<Vec<u8>, BackendError> {
        self.read_allocation_bytes(a, 0, length)
    }
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 32) as u32
    }

    /// A finite value with a random sign, mantissa and an exponent near 1.
    fn value(&mut self) -> f32 {
        let bits = self.next();
        let exponent = 120 + (bits >> 8) % 12;
        f32::from_bits((bits & 0x8000_0000) | (exponent << 23) | (self.next() & 0x007F_FFFF))
    }
}

fn device() -> RocmDeviceMemory {
    let devices = ok(RocmBackend::new().enumerate_devices());
    let device = ok(select_device(
        &devices,
        DeviceSelection::Exact(DeviceId::new(atlas_backend_rocm::ROCM_BACKEND, 0)),
    ));
    ok(RocmDeviceMemory::open(device))
}

fn upload<M: DeviceMemoryBackend>(memory: &mut M, bytes: &[u8]) -> M::Allocation {
    let mut a = ok(memory.allocate_device_bytes(bytes.len() as u64));
    ok(memory.populate_device_allocation_from_host(&mut a, 0, bytes));
    a
}

fn run<M: SequentialLinearExecutionBackend>(
    memory: &mut M,
    x: &M::Allocation,
    w: &M::Allocation,
    w_offset: u64,
    w_bytes: u64,
    y: &mut M::Allocation,
    (cols, rows, dtype, precision): (u64, u64, StoredDType, ActivationPrecision),
) {
    let xv = ok(DeviceAllocationView::new(x, 0, cols * 4));
    let wv = ok(DeviceAllocationView::new(w, w_offset, w_bytes));
    let yv = ok(DeviceAllocationViewMut::new(y, 0, rows * 4));
    ok(memory.execute_sequential_linear(xv, wv, None, cols, rows, dtype, precision, yv));
}

/// One case on both backends; true when every output bit agrees.
fn compare(
    rocm: &mut RocmDeviceMemory,
    cpu: &mut ReferenceDeviceMemory,
    rng: &mut Rng,
    (cols, rows, dtype, precision, skew): (u64, u64, StoredDType, ActivationPrecision, u64),
) -> bool {
    let element: u64 = if dtype == StoredDType::F32 { 4 } else { 2 };
    let count = (rows * cols) as usize;
    let mut stored = vec![0_u8; skew as usize];
    for _ in 0..count {
        let v = rng.value();
        if dtype == StoredDType::F32 {
            stored.extend_from_slice(&v.to_le_bytes());
        } else {
            stored.extend_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes());
        }
    }
    let input: Vec<u8> = (0..cols).flat_map(|_| rng.value().to_le_bytes()).collect();
    let mut results = Vec::new();
    let shape = (cols, rows, dtype, precision);
    let w_bytes = rows * cols * element;
    let (xr, wr) = (upload(rocm, &input), upload(rocm, &stored));
    let mut yr = ok(rocm.allocate_device_bytes(rows * 4));
    run(rocm, &xr, &wr, skew, w_bytes, &mut yr, shape);
    ok(rocm.wait());
    results.push(ok(rocm.read(&yr, rows * 4)));
    let (xc, wc) = (upload(cpu, &input), upload(cpu, &stored));
    let mut yc = ok(cpu.allocate_device_bytes(rows * 4));
    run(cpu, &xc, &wc, skew, w_bytes, &mut yc, shape);
    results.push(ok(cpu.read(&yc, rows * 4)));
    for mut a in [xr, wr, yr] {
        ok(rocm.release_device_allocation(&mut a));
    }
    for mut a in [xc, wc, yc] {
        ok(cpu.release_device_allocation(&mut a));
    }
    results[0] == results[1]
}

#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd; run in release"]
fn sequential_linear_bit_equal_rocm() {
    let mut rocm = device();
    let mut cpu = ReferenceDeviceMemory::with_reported_capacity(8 << 30);
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    // Real shapes (the lm_head one cut to a row count that is not a tile
    // multiple), then odd shapes: columns not a multiple of 8 or 4, rows not a
    // multiple of any tile, one row, one column.
    let mut shapes: Vec<(u64, u64)> = SHAPES.iter().map(|&(_, c, r)| (c, r.min(4099))).collect();
    shapes.extend([
        (1, 1),
        (1, 70),
        (7, 3),
        (8, 33),
        (9, 65),
        (12, 17),
        (16, 31),
        (24, 129),
        (100, 7),
        (127, 130),
        (136, 63),
        (2049, 40),
        (2056, 100),
        (3000, 257),
        (4104, 20),
    ]);
    let mut failures = 0;
    for (cols, rows) in shapes {
        for dtype in [StoredDType::F32, StoredDType::Bf16] {
            for precision in [ActivationPrecision::Bf16, ActivationPrecision::F32] {
                for skew in [0, 16, if dtype == StoredDType::F32 { 4 } else { 2 }] {
                    let case = (cols, rows, dtype, precision, skew);
                    if !compare(&mut rocm, &mut cpu, &mut rng, case) {
                        println!(
                            "MISMATCH cols {cols} rows {rows} {dtype:?} {precision:?} skew {skew}"
                        );
                        failures += 1;
                    }
                }
            }
        }
    }
    assert_eq!(failures, 0, "outputs differ from the CPU reference");
    println!("sequential linear: all cases bit-equal to the CPU reference");
}

#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd; run in release with --nocapture"]
fn sequential_linear_microbench_rocm() {
    let mut memory = device();
    let mut rng = Rng(0x1234_5678_9ABC_DEF1);
    println!(
        "{:<28} {:>6} {:>12} {:>16} {:>9}",
        "shape", "iters", "us/call sync", "us/call batched", "GB/s"
    );
    for (name, cols, rows) in SHAPES {
        let w_bytes = rows * cols * 2;
        let copies = (CYCLE_BYTES / w_bytes).clamp(1, 256);
        let stored: Vec<u8> = (0..copies * rows * cols)
            .flat_map(|_| ((rng.value().to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        let w = upload(&mut memory, &stored);
        let x = upload(
            &mut memory,
            &(0..cols)
                .flat_map(|_| rng.value().to_le_bytes())
                .collect::<Vec<u8>>(),
        );
        let mut y = ok(memory.allocate_device_bytes(rows * 4));
        ok(memory.wait());
        let shape = (cols, rows, StoredDType::Bf16, ActivationPrecision::Bf16);
        let iterations = if rows > 100_000 { 20 } else { 400 };
        for i in 0..iterations {
            run(
                &mut memory,
                &x,
                &w,
                (i % copies) * w_bytes,
                w_bytes,
                &mut y,
                shape,
            );
        }
        ok(memory.wait());
        let started = Instant::now();
        for i in 0..iterations {
            run(
                &mut memory,
                &x,
                &w,
                (i % copies) * w_bytes,
                w_bytes,
                &mut y,
                shape,
            );
            ok(memory.wait());
        }
        let synced = started.elapsed().as_secs_f64() / iterations as f64;
        let started = Instant::now();
        for i in 0..iterations {
            run(
                &mut memory,
                &x,
                &w,
                (i % copies) * w_bytes,
                w_bytes,
                &mut y,
                shape,
            );
        }
        ok(memory.wait());
        let batched = started.elapsed().as_secs_f64() / iterations as f64;
        println!(
            "{name:<28} {iterations:>6} {:>12.1} {:>16.1} {:>9.1}",
            synced * 1e6,
            batched * 1e6,
            w_bytes as f64 / batched / 1e9
        );
        for mut a in [w, x, y] {
            ok(memory.release_device_allocation(&mut a));
        }
    }
}

/// The real low-rank hyper mix (norm, down plus inject, up) at the Qwen4 shape: 4 streams x 2048 hidden, rank 256
/// (the down launch covers 260 rows of 8192 BF16 columns). Down weights cycle through `CYCLE_BYTES` of copies.
#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd; run in release with --nocapture"]
fn low_rank_hyper_mix_microbench_rocm() {
    let mut memory = device();
    let mut rng = Rng(0x0BAD_CAFE_1234_5678);
    let (streams, hidden, rank) = (4_u64, 2048_u64, 256_u64);
    let width = streams * hidden;
    let mut bf16 = |memory: &mut RocmDeviceMemory, count: u64, copies: u64| {
        let one: Vec<u8> = (0..count)
            .flat_map(|_| ((rng.value().to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        let all: Vec<u8> = (0..copies).flat_map(|_| one.iter().copied()).collect();
        upload(memory, &all)
    };
    let down_bytes = rank * width * 2;
    let copies = (CYCLE_BYTES / down_bytes).clamp(1, 256);
    let down = bf16(&mut memory, rank * width, copies);
    let norm = bf16(&mut memory, width, 1);
    let up = bf16(&mut memory, width * rank, 1);
    let inject = bf16(&mut memory, streams * width, 1);
    let x = upload(
        &mut memory,
        &(0..width)
            .flat_map(|_| rng.value().to_le_bytes())
            .collect::<Vec<u8>>(),
    );
    let mut coefficients = ok(memory.allocate_device_bytes(streams * 4));
    let mut mixed = ok(memory.allocate_device_bytes(hidden * 4));
    let geometry = ok(LowRankHyperGeometry::new(
        streams,
        hidden,
        rank,
        1e-6,
        ActivationPrecision::Bf16,
        StoredDType::Bf16,
    ));
    let mut call = |memory: &mut RocmDeviceMemory, i: u64, sync: bool| {
        let weights = LowRankHyperWeights {
            norm: ok(DeviceAllocationView::new(&norm, 0, width * 2)),
            down: ok(DeviceAllocationView::new(
                &down,
                (i % copies) * down_bytes,
                down_bytes,
            )),
            down_scale: None,
            up: ok(DeviceAllocationView::new(&up, 0, width * rank * 2)),
            up_scale: None,
        };
        let inject = HyperInject {
            weights: ok(DeviceAllocationView::new(&inject, 0, streams * width * 2)),
            output: ok(DeviceAllocationViewMut::new(
                &mut coefficients,
                0,
                streams * 4,
            )),
        };
        ok(memory.execute_low_rank_hyper_mix(
            ok(DeviceAllocationView::new(&x, 0, width * 4)),
            weights,
            Some(inject),
            geometry,
            ok(DeviceAllocationViewMut::new(&mut mixed, 0, hidden * 4)),
        ));
        if sync {
            ok(memory.wait());
        }
    };
    let iterations = 400;
    for i in 0..iterations {
        call(&mut memory, i, false);
    }
    ok(memory.wait());
    let started = Instant::now();
    for i in 0..iterations {
        call(&mut memory, i, true);
    }
    let synced = started.elapsed().as_secs_f64() / iterations as f64;
    let started = Instant::now();
    for i in 0..iterations {
        call(&mut memory, i, false);
    }
    ok(memory.wait());
    let batched = started.elapsed().as_secs_f64() / iterations as f64;
    println!(
        "hyper mix 4x2048 rank 256 (81/token): {:.1} us/call sync, {:.1} us/call batched",
        synced * 1e6,
        batched * 1e6
    );
}

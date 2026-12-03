use atlas_backend::*;
use atlas_backend_cpu::*;
use atlas_backend_rocm::*;
use atlas_core::StoredDType;

use atlas_testkit::ok;
fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_linear_f32_bf16_matches_cpu_oracle() {
    let ordinal = match std::env::var("ATLAS_ROCM_TEST_ORDINAL") {
        Ok(v) => ok(v.parse::<u32>()),
        Err(_) => 0,
    };
    let devices = ok(RocmBackend::new().enumerate_devices());
    let device = ok(select_device(
        &devices,
        DeviceSelection::Exact(DeviceId::new(BackendKind::Rocm, ordinal)),
    ));
    println!(
        "Atlas DeviceId={:?} ROCm ordinal={} device={} architecture={}",
        device.id(),
        ordinal,
        device.name(),
        device.architecture().unwrap_or("unknown")
    );
    let mut gpu = ok(RocmDeviceMemory::open(device));
    let started = std::time::Instant::now();
    let mut total_bytes = 0;
    for dtype in [StoredDType::F32, StoredDType::Bf16] {
        let x = bytes(&[2., -1., 0.5]);
        let values = [1_f32, 2., 4., -2., 3., 8.];
        let w = if dtype == StoredDType::F32 {
            bytes(&values)
        } else {
            values
                .iter()
                .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
                .collect()
        };
        let mut cpu = ReferenceDeviceMemory::with_reported_capacity(128);
        let mut ci = ok(cpu.allocate_device_bytes(12));
        ok(cpu.populate_device_allocation_from_host(&mut ci, 0, &x));
        let mut cw = ok(cpu.allocate_device_bytes(w.len() as u64));
        ok(cpu.populate_device_allocation_from_host(&mut cw, 0, &w));
        let mut co = ok(cpu.allocate_device_bytes(8));
        ok(cpu.execute_linear_to_f32(
            ok(DeviceAllocationView::new(&ci, 0, 12)),
            ok(DeviceAllocationView::new(&cw, 0, w.len() as u64)),
            3,
            2,
            dtype,
            ok(DeviceAllocationViewMut::new(&mut co, 0, 8)),
        ));
        ok(cpu.synchronize_linear_execution());
        let expected = ok(cpu.read_allocation_bytes(&co, 0, 8));
        let mut gi = ok(gpu.allocate_device_bytes(12));
        ok(gpu.populate_device_allocation_from_host(&mut gi, 0, &x));
        let mut gw = ok(gpu.allocate_device_bytes(w.len() as u64));
        ok(gpu.populate_device_allocation_from_host(&mut gw, 0, &w));
        ok(gpu.synchronize_device_transfers());
        let mut go = ok(gpu.allocate_device_bytes(8));
        ok(gpu.execute_linear_to_f32(
            ok(DeviceAllocationView::new(&gi, 0, 12)),
            ok(DeviceAllocationView::new(&gw, 0, w.len() as u64)),
            3,
            2,
            dtype,
            ok(DeviceAllocationViewMut::new(&mut go, 0, 8)),
        ));
        ok(gpu.synchronize_linear_execution());
        let actual = ok(gpu.read_allocation_bytes(&go, 0, 8));
        for (a, b) in actual
            .as_chunks::<4>()
            .0
            .iter()
            .zip(expected.as_chunks::<4>().0.iter())
        {
            let a = f32::from_le_bytes(*a);
            let b = f32::from_le_bytes(*b);
            assert!((a - b).abs() <= 1e-6, "{a} vs {b}");
        }
        total_bytes += 12 + w.len() + 8;
        ok(gpu.release_device_allocation(&mut go));
        ok(gpu.release_device_allocation(&mut gw));
        ok(gpu.release_device_allocation(&mut gi));
        ok(cpu.release_device_allocation(&mut co));
        ok(cpu.release_device_allocation(&mut cw));
        ok(cpu.release_device_allocation(&mut ci));
    }
    println!(
        "linear bytes_processed={total_bytes} elapsed_us={}",
        started.elapsed().as_micros()
    );
}

fn lcg_values(seed: u64, count: usize, scale: f32) -> Vec<f32> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((state >> 33) as u32 % 2001) as f32 - 1000.) / 1000. * scale
        })
        .collect()
}

trait Readable: DeviceMemoryBackend {
    fn read(&self, a: &Self::Allocation, length: u64) -> Vec<u8>;
}
impl Readable for ReferenceDeviceMemory {
    fn read(&self, a: &Self::Allocation, length: u64) -> Vec<u8> {
        ok(self.read_allocation_bytes(a, 0, length))
    }
}
impl Readable for RocmDeviceMemory {
    fn read(&self, a: &Self::Allocation, length: u64) -> Vec<u8> {
        ok(self.read_allocation_bytes(a, 0, length))
    }
}

fn run_linear<B: LinearExecutionBackend + Readable>(
    backend: &mut B,
    input: &[u8],
    weights: &[u8],
    columns: u64,
    rows: u64,
    dtype: StoredDType,
) -> Vec<u8> {
    let mut i = ok(backend.allocate_device_bytes(input.len() as u64));
    ok(backend.populate_device_allocation_from_host(&mut i, 0, input));
    let mut w = ok(backend.allocate_device_bytes(weights.len() as u64));
    ok(backend.populate_device_allocation_from_host(&mut w, 0, weights));
    ok(backend.synchronize_device_transfers());
    let out_bytes = rows * 4;
    let mut o = ok(backend.allocate_device_bytes(out_bytes));
    ok(backend.execute_linear_to_f32(
        ok(DeviceAllocationView::new(&i, 0, input.len() as u64)),
        ok(DeviceAllocationView::new(&w, 0, weights.len() as u64)),
        columns,
        rows,
        dtype,
        ok(DeviceAllocationViewMut::new(&mut o, 0, out_bytes)),
    ));
    ok(backend.synchronize_linear_execution());
    let out = backend.read(&o, out_bytes);
    ok(backend.release_device_allocation(&mut o));
    ok(backend.release_device_allocation(&mut w));
    ok(backend.release_device_allocation(&mut i));
    out
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_linear_blocked_accumulation_is_bit_identical_to_the_cpu_reference() {
    let ordinal = match std::env::var("ATLAS_ROCM_TEST_ORDINAL") {
        Ok(v) => ok(v.parse::<u32>()),
        Err(_) => 0,
    };
    let devices = ok(RocmBackend::new().enumerate_devices());
    let device = ok(select_device(
        &devices,
        DeviceSelection::Exact(DeviceId::new(BackendKind::Rocm, ordinal)),
    ));
    println!(
        "Atlas DeviceId={:?} ROCm ordinal={ordinal} device={}",
        device.id(),
        device.name()
    );
    let mut gpu = ok(RocmDeviceMemory::open(device));
    let mut cpu = ReferenceDeviceMemory::with_reported_capacity(1 << 28);
    let tiny = 2_f32.powi(-24);
    let mut cases: Vec<(u64, u64, Vec<f32>, Vec<f32>)> = Vec::new();
    // The 130-column literal that distinguishes blocked from flat summation.
    let mut x = vec![0_f32; 130];
    x[0] = 1.;
    x[128] = 1.;
    x[129] = 1.;
    let mut w = vec![0_f32; 130];
    w[0] = 1.;
    w[128] = tiny;
    w[129] = tiny;
    cases.push((130, 1, x, w));
    for (columns, rows) in [(4096_u64, 256_u64), (129, 7), (257, 5), (1000, 33)] {
        cases.push((
            columns,
            rows,
            lcg_values(columns ^ 0x55, columns as usize, 4.),
            lcg_values(rows ^ 0xaa, (columns * rows) as usize, 0.25),
        ));
    }
    for (columns, rows, x, w) in cases {
        for dtype in [StoredDType::F32, StoredDType::Bf16] {
            let weight_bytes: Vec<u8> = if dtype == StoredDType::F32 {
                bytes(&w)
            } else {
                w.iter()
                    .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
                    .collect()
            };
            let input = bytes(&x);
            let expected = run_linear(&mut cpu, &input, &weight_bytes, columns, rows, dtype);
            let actual = run_linear(&mut gpu, &input, &weight_bytes, columns, rows, dtype);
            let mismatches = actual
                .as_chunks::<4>()
                .0
                .iter()
                .zip(expected.as_chunks::<4>().0.iter())
                .filter(|(a, b)| a != b)
                .count();
            println!("columns={columns} rows={rows} dtype={dtype:?} bit_mismatches={mismatches}");
            assert_eq!(actual, expected, "columns={columns} rows={rows} {dtype:?}");
        }
    }
}

#![cfg(feature = "rocm")]
use atlas_backends::*;
use atlas_core::StoredDType;

fn ok<T, E: std::fmt::Debug>(r: Result<T, E>) -> T {
    match r {
        Ok(v) => v,
        Err(e) => panic!("{e:?}"),
    }
}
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
        for (a, b) in actual.chunks_exact(4).zip(expected.chunks_exact(4)) {
            let a = f32::from_le_bytes(ok(a.try_into()));
            let b = f32::from_le_bytes(ok(b.try_into()));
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

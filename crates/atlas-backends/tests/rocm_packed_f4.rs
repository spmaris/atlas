#![cfg(feature = "rocm")]
use atlas_backends::*;
fn ok<T, E: std::fmt::Debug>(r: Result<T, E>) -> T {
    r.unwrap()
}
fn evaluate<B: PackedF4ExecutionBackend + RouterScoreReadbackBackend>(b: &mut B) -> [f32; 3] {
    let x: Vec<_> = (0..34).map(|i| (i as f32 - 16.) / 16.).collect();
    let w: Vec<u8> = (0..51).map(|i| (i * 37) as u8).collect();
    let s = [127, 128, 126, 127, 128, 126];
    let mut a = ok(b.allocate_device_bytes(136));
    ok(b.populate_device_allocation_from_host(
        &mut a,
        0,
        &x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
    ));
    let mut weights = ok(b.allocate_device_bytes(51));
    ok(b.populate_device_allocation_from_host(&mut weights, 0, &w));
    let mut scales = ok(b.allocate_device_bytes(6));
    ok(b.populate_device_allocation_from_host(&mut scales, 0, &s));
    let mut out = ok(b.allocate_device_bytes(12));
    ok(b.synchronize_device_transfers());
    ok(b.execute_packed_f4_to_f32(
        ok(DeviceAllocationView::new(&a, 0, 136)),
        ok(DeviceAllocationView::new(&weights, 0, 51)),
        ok(DeviceAllocationView::new(&scales, 0, 6)),
        ok(PackedF4Geometry::new(34, 3)),
        ok(DeviceAllocationViewMut::new(&mut out, 0, 12)),
    ));
    ok(b.synchronize_packed_f4());
    let mut values = [0.; 3];
    ok(b.read_router_scores(ok(DeviceAllocationView::new(&out, 0, 12)), &mut values));
    ok(b.synchronize_router_score_readback());
    for a in [&mut out, &mut a, &mut weights, &mut scales] {
        ok(b.release_device_allocation(a));
    }
    values
}
#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn rocm_packed_f4_rows_and_partial_blocks_match_cpu() {
    let ordinal = std::env::var("ATLAS_ROCM_TEST_ORDINAL")
        .map(|s| ok(s.parse()))
        .unwrap_or(0);
    let device = ok(select_device(
        &ok(RocmBackend::new().enumerate_devices()),
        DeviceSelection::Exact(DeviceId::new(BackendKind::Rocm, ordinal)),
    ));
    println!(
        "Atlas DeviceId={:?} ROCm ordinal={ordinal} device={} architecture={}",
        device.id(),
        device.name(),
        device.architecture().unwrap_or("unknown")
    );
    let started = std::time::Instant::now();
    let expected = evaluate(&mut ReferenceDeviceMemory::new());
    let actual = evaluate(&mut ok(RocmDeviceMemory::open(device)));
    assert_eq!(actual, expected);
    println!(
        "packed_f4 bytes_processed=217 elapsed_us={}",
        started.elapsed().as_micros()
    );
}

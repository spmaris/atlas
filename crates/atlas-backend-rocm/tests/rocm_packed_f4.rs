#![cfg(feature = "rocm")]
use atlas_backend::*;
use atlas_backend_cpu::*;
use atlas_backend_rocm::*;
use atlas_testkit::ok;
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
fn evaluate_blocks<B: PackedF4ExecutionBackend + RouterScoreReadbackBackend>(
    b: &mut B,
    columns: usize,
    rows: usize,
    literal: bool,
) -> Vec<u32> {
    let blocks = columns.div_ceil(32);
    let mut x: Vec<f32> = (0..columns)
        .map(|i| ((i * 29 + 7) % 61) as f32 / 17. - 1.7)
        .collect();
    let mut w: Vec<u8> = (0..rows * columns / 2)
        .map(|i| (i * 53 + 11) as u8)
        .collect();
    let mut s: Vec<u8> = (0..rows * blocks)
        .map(|i| 124 + (i * 5 % 7) as u8)
        .collect();
    if literal {
        // 1.0 from block 0 plus two 0.75 * 2^-24 terms from block 1: flat order
        // stays at 1.0, block-then-scale order rounds up to 1 + 2^-23.
        x = vec![0.; columns];
        x[0] = 1.;
        x[32] = 3. * 2_f32.powi(-26);
        x[33] = 3. * 2_f32.powi(-26);
        w = vec![0; rows * columns / 2];
        for row in 0..rows {
            w[row * columns / 2] = 0x02;
            w[row * columns / 2 + 16] = 0x22;
        }
        s = vec![127; rows * blocks];
    }
    let mut input = ok(b.allocate_device_bytes((columns * 4) as u64));
    ok(b.populate_device_allocation_from_host(
        &mut input,
        0,
        &x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
    ));
    let mut weights = ok(b.allocate_device_bytes(w.len() as u64));
    ok(b.populate_device_allocation_from_host(&mut weights, 0, &w));
    let mut scales = ok(b.allocate_device_bytes(s.len() as u64));
    ok(b.populate_device_allocation_from_host(&mut scales, 0, &s));
    let mut out = ok(b.allocate_device_bytes((rows * 4) as u64));
    ok(b.synchronize_device_transfers());
    ok(b.execute_packed_f4_to_f32(
        ok(DeviceAllocationView::new(&input, 0, (columns * 4) as u64)),
        ok(DeviceAllocationView::new(&weights, 0, w.len() as u64)),
        ok(DeviceAllocationView::new(&scales, 0, s.len() as u64)),
        ok(PackedF4Geometry::new(columns as u64, rows as u64)),
        ok(DeviceAllocationViewMut::new(&mut out, 0, (rows * 4) as u64)),
    ));
    ok(b.synchronize_packed_f4());
    let mut values = vec![0.; rows];
    ok(b.read_router_scores(
        ok(DeviceAllocationView::new(&out, 0, (rows * 4) as u64)),
        &mut values,
    ));
    ok(b.synchronize_router_score_readback());
    for a in [&mut out, &mut input, &mut weights, &mut scales] {
        ok(b.release_device_allocation(a));
    }
    values.iter().map(|v| v.to_bits()).collect()
}
#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn rocm_packed_f4_block_then_scale_order_is_bit_exact_with_cpu() {
    let ordinal = std::env::var("ATLAS_ROCM_TEST_ORDINAL")
        .map(|s| ok(s.parse()))
        .unwrap_or(0);
    let device = ok(select_device(
        &ok(RocmBackend::new().enumerate_devices()),
        DeviceSelection::Exact(DeviceId::new(BackendKind::Rocm, ordinal)),
    ));
    let mut rocm = ok(RocmDeviceMemory::open(device));
    let mut cpu = ReferenceDeviceMemory::new();
    let literal_cpu = evaluate_blocks(&mut cpu, 34, 3, true);
    let literal_rocm = evaluate_blocks(&mut rocm, 34, 3, true);
    assert_eq!(literal_cpu, vec![(1.0_f32 + 2_f32.powi(-23)).to_bits(); 3]);
    assert_eq!(literal_rocm, literal_cpu);
    let mut compared = 0;
    for (columns, rows) in [(34, 5), (64, 7), (130, 9), (1000, 11), (4096, 13)] {
        let expected = evaluate_blocks(&mut cpu, columns, rows, false);
        let actual = evaluate_blocks(&mut rocm, columns, rows, false);
        assert_eq!(actual, expected, "columns {columns} rows {rows}");
        compared += actual.len();
    }
    println!("packed_f4 block order: {compared} values bit-identical to CPU");
}

#![cfg(feature = "rocm")]
use atlas_backends::*;
use atlas_core::*;
fn ok<T, E: std::fmt::Debug>(r: Result<T, E>) -> T {
    match r {
        Ok(v) => v,
        Err(e) => panic!("{e:?}"),
    }
}
fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|v| v.to_le_bytes()).collect()
}
fn score<B: LinearExecutionBackend + RouterScoreReadbackBackend>(
    b: &mut B,
    dtype: StoredDType,
) -> [f32; 3] {
    let values = [1_f32, 2., 4., 0., 0., 4., 0., 0., -2.];
    let w = if dtype == StoredDType::F32 {
        bytes(&values)
    } else {
        values
            .iter()
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect()
    };
    let mut input = ok(b.allocate_device_bytes(12));
    ok(b.populate_device_allocation_from_host(&mut input, 0, &bytes(&[2., -1., 0.5])));
    let mut weights = ok(b.allocate_device_bytes(w.len() as u64));
    ok(b.populate_device_allocation_from_host(&mut weights, 0, &w));
    ok(b.synchronize_device_transfers());
    let mut output = ok(b.allocate_device_bytes(12));
    ok(b.execute_linear_to_f32(
        ok(DeviceAllocationView::new(&input, 0, 12)),
        ok(DeviceAllocationView::new(&weights, 0, w.len() as u64)),
        3,
        3,
        dtype,
        ok(DeviceAllocationViewMut::new(&mut output, 0, 12)),
    ));
    ok(b.synchronize_linear_execution());
    let mut scores = [0.; 3];
    ok(b.read_router_scores(ok(DeviceAllocationView::new(&output, 0, 12)), &mut scores));
    ok(b.synchronize_router_score_readback());
    for a in [&mut output, &mut weights, &mut input] {
        ok(b.release_device_allocation(a));
    }
    scores
}
#[test]
#[ignore = "requires accessible ROCm ordinal and /dev/kfd"]
fn rocm_router_scores_and_stable_selection_match_cpu() {
    let ordinal = std::env::var("ATLAS_ROCM_TEST_ORDINAL")
        .map(|s| ok(s.parse()))
        .unwrap_or(0);
    let devices = ok(RocmBackend::new().enumerate_devices());
    let device = ok(select_device(
        &devices,
        DeviceSelection::Exact(DeviceId::new(BackendKind::Rocm, ordinal)),
    ));
    println!(
        "Atlas DeviceId={:?} ROCm ordinal={ordinal} device={} architecture={}",
        device.id(),
        device.name(),
        device.architecture().unwrap_or("unknown")
    );
    let mut gpu = ok(RocmDeviceMemory::open(device));
    let started = std::time::Instant::now();
    let plan = ok(DenseRoutingPlan::new(
        3,
        vec![
            WeightGroupId::new(8),
            WeightGroupId::new(2),
            WeightGroupId::new(9),
        ],
        2,
        RoutingNormalization::SelectedSoftmax,
    ));
    let mut processed = 0;
    for dtype in [StoredDType::F32, StoredDType::Bf16] {
        let expected = score(&mut ReferenceDeviceMemory::new(), dtype);
        let actual = score(&mut gpu, dtype);
        assert_eq!(actual, [2., 2., -1.]);
        for (a, b) in actual.iter().zip(expected) {
            assert!((*a - b).abs() < 1e-6);
        }
        assert_eq!(
            ok(RoutingDecision::from_scores(&plan, &actual)),
            ok(RoutingDecision::from_scores(&plan, &expected))
        );
        processed += 12 + if dtype == StoredDType::F32 { 36 } else { 18 } + 12 + 12;
    }
    println!(
        "router bytes_processed={processed} elapsed_us={}",
        started.elapsed().as_micros()
    );
}

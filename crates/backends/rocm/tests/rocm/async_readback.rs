use atlas_backend::*;
use atlas_backend_rocm::*;
use atlas_core::StoredDType;
use atlas_testkit::ok;

fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn open() -> RocmDeviceMemory {
    let ordinal = std::env::var("ATLAS_ROCM_TEST_ORDINAL")
        .map(|s| ok(s.parse()))
        .unwrap_or(0);
    let device = ok(select_device(
        &ok(RocmBackend::new().enumerate_devices()),
        DeviceSelection::Exact(DeviceId::new(atlas_backend_rocm::ROCM_BACKEND, ordinal)),
    ));
    ok(RocmDeviceMemory::open(device))
}

fn upload(b: &mut RocmDeviceMemory, data: &[u8]) -> RocmAllocation {
    let mut allocation = ok(b.allocate_device_bytes(data.len() as u64));
    ok(b.populate_device_allocation_from_host(&mut allocation, 0, data));
    allocation
}

#[test]
#[ignore = "requires accessible ROCm ordinal and /dev/kfd"]
fn rocm_async_readback_is_ordered_before_later_kernels_and_bit_equal() {
    let mut b = open();
    let input = upload(&mut b, &bytes(&[2., -1., 0.5]));
    let weights = upload(&mut b, &bytes(&[1_f32, 2., 4., 0., 0., 4., 0., 0., -2.]));
    let mut y = upload(&mut b, &bytes(&[7., 8., 9.]));
    ok(b.wait());

    let pending = ok(b.begin_read_f32(ok(DeviceAllocationView::new(&y, 0, 12)), 3));
    ok(b.execute_linear_to_f32(
        ok(DeviceAllocationView::new(&input, 0, 12)),
        ok(DeviceAllocationView::new(&weights, 0, 36)),
        3,
        3,
        StoredDType::F32,
        ok(DeviceAllocationViewMut::new(&mut y, 0, 12)),
    ));
    let mut before = [0.0_f32; 3];
    ok(b.finish_read_f32(pending, &mut before));
    assert_eq!(before, [7., 8., 9.]);
    ok(b.wait());
    let mut after = [0.0_f32; 3];
    ok(b.read_f32_slice(ok(DeviceAllocationView::new(&y, 0, 12)), &mut after));
    assert_eq!(after, [2., 2., -1.]);

    // A larger readback regrows the pinned buffer; a begun, never finished readback is
    // superseded by the next begin.
    let wide: Vec<f32> = (0..5000_u32)
        .map(|i| f32::from_bits(0x3f80_0000 ^ i.wrapping_mul(2_654_435_761) >> 9))
        .collect();
    let big = upload(&mut b, &bytes(&wide));
    let _dropped = ok(b.begin_read_f32(ok(DeviceAllocationView::new(&y, 0, 12)), 3));
    let pending = ok(b.begin_read_f32(ok(DeviceAllocationView::new(&big, 0, 20_000)), 5000));
    let mut async_out = vec![0.0_f32; 5000];
    ok(b.finish_read_f32(pending, &mut async_out));
    let mut blocking = vec![0.0_f32; 5000];
    ok(b.read_f32_slice(
        ok(DeviceAllocationView::new(&big, 0, 20_000)),
        &mut blocking,
    ));
    assert!(
        async_out
            .iter()
            .zip(&wide)
            .zip(&blocking)
            .all(|((a, w), c)| a.to_bits() == w.to_bits() && a.to_bits() == c.to_bits())
    );
    let stale = ok(b.begin_read_f32(ok(DeviceAllocationView::new(&y, 0, 12)), 3));
    let _latest = ok(b.begin_read_f32(ok(DeviceAllocationView::new(&y, 0, 12)), 3));
    assert!(b.finish_read_f32(stale, &mut before).is_err());
}

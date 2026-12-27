use atlas_backend::*;
use atlas_backend_rocm::*;
use atlas_testkit::ok;

#[test]
#[ignore = "requires accessible ROCm ordinal and /dev/kfd"]
fn rocm_bytes_come_to_the_host_and_go_back_unchanged() {
    let ordinal = std::env::var("ATLAS_ROCM_TEST_ORDINAL")
        .map(|s| ok(s.parse()))
        .unwrap_or(0);
    let device = ok(select_device(
        &ok(RocmBackend::new().enumerate_devices()),
        DeviceSelection::Exact(DeviceId::new(ROCM_BACKEND, ordinal)),
    ));
    let mut b = ok(RocmDeviceMemory::open(device));
    // Longer than an upload slot, so both ways take the direct copy too.
    for length in [1_usize, 4097, 80 << 20] {
        let data: Vec<u8> = (0..length).map(|at| (at * 31 % 251) as u8).collect();
        let mut a = ok(b.allocate_device_bytes(length as u64));
        ok(b.populate_device_allocation_from_host(&mut a, 0, &data));
        ok(b.wait());
        let mut out = vec![0_u8; length];
        let view = ok(DeviceAllocationView::new(&a, 0, length as u64));
        ok(b.copy_device_bytes_to_host(view, &mut out));
        assert!(out == data, "{length} bytes differ");
        ok(b.release_device_allocation(&mut a));
    }
}

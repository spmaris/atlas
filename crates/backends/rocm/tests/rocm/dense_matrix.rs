use atlas_backend::{DeviceDiscovery, DeviceId, DeviceSelection, select_device};
use atlas_backend_rocm::{RocmBackend, RocmDeviceMemory};
use atlas_testkit::{dense_matrix_cases as cases, ok};

fn backend() -> RocmDeviceMemory {
    let device = ok(select_device(
        &ok(RocmBackend::new().enumerate_devices()),
        DeviceSelection::Exact(DeviceId::new(atlas_backend_rocm::ROCM_BACKEND, 0)),
    ));
    ok(RocmDeviceMemory::open(device))
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_matrix_products_follow_the_formula() {
    cases::matrix_products_follow_the_formula(&mut backend(), |m, a, length| {
        m.read_allocation_bytes(a, 0, length)
    });
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_q8_rows_decode_by_the_formula() {
    cases::rows_decode_by_the_formula(&mut backend(), |m, a, length| {
        m.read_allocation_bytes(a, 0, length)
    });
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_partial_blocks_are_refused() {
    cases::partial_blocks_are_refused(&mut backend());
}

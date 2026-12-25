use atlas_backend::{DeviceDiscovery, DeviceId, DeviceSelection, select_device};
use atlas_backend_rocm::{RocmBackend, RocmDeviceMemory};
use atlas_testkit::{backend::blocks_of_32 as cases, ok};

fn rocm() -> RocmDeviceMemory {
    let device = ok(select_device(
        &ok(RocmBackend::new().enumerate_devices()),
        DeviceSelection::Exact(DeviceId::new(atlas_backend_rocm::ROCM_BACKEND, 0)),
    ));
    ok(RocmDeviceMemory::open(device))
}

#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn rocm_products_over_blocks_of_32_equal_the_reference() {
    cases::products_equal_the_reference(&mut rocm());
}

#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn rocm_fp8_and_fp4_fake_quantisation_equal_the_reference() {
    cases::fake_quantisation_equals_the_reference(&mut rocm());
}

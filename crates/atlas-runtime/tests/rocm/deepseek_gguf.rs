use atlas_backend::{DeviceDiscovery, DeviceId, DeviceSelection, select_device};
use atlas_backend_rocm::{RocmBackend, RocmDeviceMemory};
use atlas_testkit::latent_fixture::ok;

#[path = "../runtime/deepseek_gguf_cases.rs"]
mod cases;

fn memory() -> RocmDeviceMemory {
    let device = ok(select_device(
        &ok(RocmBackend::new().enumerate_devices()),
        DeviceSelection::Exact(DeviceId::new(atlas_backend_rocm::ROCM_BACKEND, 0)),
    ));
    ok(RocmDeviceMemory::open(device))
}

#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn rocm_lossless_gguf_equals_safetensors() {
    cases::lossless_gguf_equals_safetensors(memory, |m, a, offset, length| {
        m.read_allocation_bytes(a, offset, length)
    });
}

#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn rocm_q8_0_gguf_equals_its_dequantized_values() {
    cases::q8_0_gguf_equals_its_dequantized_values(memory, |m, a, offset, length| {
        m.read_allocation_bytes(a, offset, length)
    });
}

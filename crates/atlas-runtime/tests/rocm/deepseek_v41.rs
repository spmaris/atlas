use atlas_backend::{DeviceDiscovery, DeviceId, DeviceSelection, select_device};
use atlas_backend_rocm::{RocmBackend, RocmDeviceMemory};
use atlas_testkit::deepseek_v41_engine_fixture::{exact_config, wide_config};
use atlas_testkit::ok;

#[path = "../runtime/deepseek_v41_cases.rs"]
mod cases;

use cases::Device;

fn open() -> RocmDeviceMemory {
    let device = ok(select_device(
        &ok(RocmBackend::new().enumerate_devices()),
        DeviceSelection::Exact(DeviceId::new(atlas_backend_rocm::ROCM_BACKEND, 0)),
    ));
    ok(RocmDeviceMemory::open(device))
}

const ROCM: Device<RocmDeviceMemory> = Device {
    open,
    read: |memory, allocation, offset, length| {
        memory.read_allocation_bytes(allocation, offset, length)
    },
};

#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn rocm_deepseek_v41_quantized_window_attention_and_experts() {
    cases::assert_bit_equal(&cases::window_and_experts(&exact_config(), &ROCM));
    cases::every_policy_part_shows(&exact_config(), &ROCM);
    let wide = cases::window_and_experts(&wide_config(), &ROCM);
    cases::assert_close("rocm, 160 wide", &wide, 1e-2);
}

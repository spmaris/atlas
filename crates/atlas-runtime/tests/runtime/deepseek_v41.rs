use atlas_backend_cpu::ReferenceDeviceMemory;
use atlas_oracle::config::NumericsMode::{F32, UpstreamQat};
use atlas_testkit::deepseek_v41_engine_fixture::{exact_config, wide_config};

use super::deepseek_v41_cases::{self as cases, Device};

const CPU: Device<ReferenceDeviceMemory> = Device {
    open: || ReferenceDeviceMemory::with_reported_capacity(1 << 28),
    read: |memory, allocation, offset, length| {
        memory.read_allocation_bytes(allocation, offset, length)
    },
};

#[test]
fn quantized_window_attention_and_experts_equal_the_reference() {
    cases::assert_bit_equal(&cases::window_and_experts(&exact_config(), &CPU));
}

#[test]
fn wide_quantized_window_attention_and_experts_are_close_to_the_reference() {
    let compared = cases::window_and_experts(&wide_config(), &CPU);
    cases::assert_close("cpu, 160 wide", &compared, 1e-2);
}

#[test]
fn every_part_of_the_reference_numerics_shows_in_the_window_attention() {
    cases::every_policy_part_shows(&exact_config(), &CPU);
}

#[test]
fn window_only_layers_with_carried_mixes_equal_the_reference() {
    cases::assert_exact_steps(&cases::runs(&exact_config(), 2, UpstreamQat, &CPU));
    // Without the BF16 rounding of stored tensors, the last bit of SiLU shows:
    // the reference multiplies by a sigmoid, the engine divides once.
    let steps = cases::runs(&exact_config(), 2, F32, &CPU);
    cases::assert_near_steps("cpu, 2 layers", &steps, 1e-5);
}

#[test]
fn wide_window_only_layers_with_carried_mixes_are_close_to_the_reference() {
    let steps = cases::runs(&wide_config(), 2, F32, &CPU);
    cases::assert_near_steps("cpu, 2 layers, 160 wide", &steps, 1e-4);
}

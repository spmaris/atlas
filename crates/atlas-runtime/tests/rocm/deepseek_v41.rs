use atlas_backend::{DeviceDiscovery, DeviceId, DeviceSelection, select_device};
use atlas_backend_rocm::{RocmBackend, RocmDeviceMemory};
use atlas_oracle::config::NumericsMode::{F32, UpstreamQat};
use atlas_testkit::deepseek_v41_engine_fixture::{exact_config, wide_config, with_engram};
use atlas_testkit::ok;

#[path = "../runtime/deepseek_v41_cases.rs"]
pub mod cases;

use cases::Device;

fn open() -> RocmDeviceMemory {
    let device = ok(select_device(
        &ok(RocmBackend::new().enumerate_devices()),
        DeviceSelection::Exact(DeviceId::new(atlas_backend_rocm::ROCM_BACKEND, 0)),
    ));
    ok(RocmDeviceMemory::open(device))
}

pub const ROCM: Device<RocmDeviceMemory> = Device {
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

#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn rocm_deepseek_v41_window_only_layers_with_carried_mixes() {
    cases::assert_exact_steps(&cases::runs(&exact_config(), 2, UpstreamQat, &ROCM));
    for config in [exact_config(), wide_config()] {
        let steps = cases::runs(&config, 2, F32, &ROCM);
        cases::assert_near_steps("rocm, 2 layers", &steps, 1e-4);
    }
}

#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn rocm_deepseek_v41_shared_rows_choices_and_candidates() {
    for config in [exact_config(), wide_config()] {
        let (compared, differing) = cases::shared_rows(&config, &ROCM);
        assert_eq!(differing, 0);
        cases::assert_close("rocm, shared rows", &compared, 2e-2);
    }
    cases::every_limit_shows(&exact_config(), &ROCM);
    cases::a_waiting_token_enters_its_group(&exact_config(), &ROCM);
}

#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn rocm_deepseek_v41_whole_runs() {
    cases::assert_exact_steps(&cases::runs(&exact_config(), 10, UpstreamQat, &ROCM));
    for config in [exact_config(), wide_config()] {
        let steps = cases::runs(&config, 10, F32, &ROCM);
        cases::assert_near_steps("rocm, 10 layers", &steps, 1e-4);
    }
}

#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn rocm_deepseek_v41_prompt_equals_single_tokens() {
    for mode in [F32, UpstreamQat] {
        cases::prompt_equals_single_tokens(&wide_config(), mode, &ROCM);
        cases::reuse_equals_fresh_runs(&wide_config(), mode, &ROCM);
    }
}

#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn rocm_deepseek_v41_whole_runs_with_engram_layers() {
    let exact = with_engram(exact_config());
    cases::assert_exact_steps(&cases::runs(&exact, 10, UpstreamQat, &ROCM));
    for config in [exact, with_engram(wide_config())] {
        let steps = cases::runs(&config, 10, F32, &ROCM);
        cases::assert_near_steps("rocm, 10 layers with engram", &steps, 1e-4);
    }
}

#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn rocm_deepseek_v41_engram_prompt_equals_single_tokens() {
    let config = with_engram(wide_config());
    for mode in [F32, UpstreamQat] {
        cases::prompt_equals_single_tokens(&config, mode, &ROCM);
        cases::reuse_equals_fresh_runs(&config, mode, &ROCM);
    }
}

#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn rocm_deepseek_v41_read_ahead_limits_change_nothing() {
    cases::read_ahead_limits_change_nothing(&exact_config(), &ROCM);
}

#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn rocm_deepseek_v41_prompt_lanes_change_nothing() {
    cases::prompt_lanes_change_nothing(&with_engram(exact_config()), &ROCM);
}

#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn rocm_deepseek_v41_a_stopped_prompt_changes_no_later_one() {
    cases::a_stopped_prompt_changes_no_later_one(&with_engram(exact_config()), &ROCM);
}

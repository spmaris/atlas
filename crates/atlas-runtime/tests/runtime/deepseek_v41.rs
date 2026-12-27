use atlas_backend_cpu::ReferenceDeviceMemory;
use atlas_oracle::config::NumericsMode::{F32, UpstreamQat};
use atlas_testkit::deepseek_v41_engine_fixture::{exact_config, wide_config, with_engram};

use super::deepseek_v41_cases::{self as cases, Device};

pub const CPU: Device<ReferenceDeviceMemory> = Device {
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

#[test]
fn shared_rows_choices_and_candidates_equal_the_reference() {
    let (compared, differing) = cases::shared_rows(&exact_config(), &CPU);
    assert_eq!(differing, 0);
    cases::assert_bit_equal(&compared);
}

#[test]
fn wide_shared_rows_are_close_to_the_reference() {
    let (compared, differing) = cases::shared_rows(&wide_config(), &CPU);
    assert_eq!(differing, 0);
    cases::assert_close("cpu, shared rows, 160 wide", &compared, 2e-2);
}

#[test]
fn whole_runs_equal_the_reference() {
    cases::assert_exact_steps(&cases::runs(&exact_config(), 10, UpstreamQat, &CPU));
    // Without the BF16 rounding of stored tensors, the last bit of SiLU shows:
    // the reference multiplies by a sigmoid, the engine divides once.
    let steps = cases::runs(&exact_config(), 10, F32, &CPU);
    cases::assert_near_steps("cpu, 10 layers", &steps, 1e-5);
}

#[test]
fn wide_whole_runs_are_close_to_the_reference() {
    let steps = cases::runs(&wide_config(), 10, F32, &CPU);
    cases::assert_near_steps("cpu, 10 layers, 160 wide", &steps, 1e-4);
}

#[test]
fn whole_runs_with_engram_layers_equal_the_reference() {
    let config = with_engram(exact_config());
    for layers in [2, 5, 10] {
        cases::assert_exact_steps(&cases::runs(&config, layers, UpstreamQat, &CPU));
    }
    let steps = cases::runs(&config, 10, F32, &CPU);
    cases::assert_near_steps("cpu, 10 layers with engram", &steps, 1e-5);
}

#[test]
fn wide_whole_runs_with_engram_layers_are_close_to_the_reference() {
    let steps = cases::runs(&with_engram(wide_config()), 10, F32, &CPU);
    cases::assert_near_steps("cpu, 10 layers with engram, 160 wide", &steps, 1e-4);
}

#[test]
fn a_prompt_read_at_once_equals_single_tokens() {
    for mode in [F32, UpstreamQat] {
        for config in [exact_config(), wide_config()] {
            cases::prompt_equals_single_tokens(&config, mode, &CPU);
            cases::prompt_equals_single_tokens(&with_engram(config), mode, &CPU);
        }
    }
}

#[test]
fn reused_caches_equal_fresh_runs() {
    for mode in [F32, UpstreamQat] {
        cases::reuse_equals_fresh_runs(&exact_config(), mode, &CPU);
        cases::reuse_equals_fresh_runs(&with_engram(exact_config()), mode, &CPU);
    }
}

#[test]
fn every_size_limit_takes_effect() {
    cases::every_limit_shows(&exact_config(), &CPU);
}

#[test]
fn a_waiting_token_enters_its_group() {
    cases::a_waiting_token_enters_its_group(&exact_config(), &CPU);
}

#[test]
fn read_ahead_limits_change_nothing() {
    cases::read_ahead_limits_change_nothing(&exact_config(), &CPU);
}

#[test]
fn prompt_lanes_change_nothing() {
    cases::prompt_lanes_change_nothing(&with_engram(exact_config()), &CPU);
}

#[test]
fn a_stopped_prompt_changes_no_later_one() {
    cases::a_stopped_prompt_changes_no_later_one(&with_engram(exact_config()), &CPU);
}

//! The number of attention layers kept in host memory: none while the context
//! fits the device, the fewest that make it fit, and the refusals.

use atlas_backend::MemoryModel;
use atlas_backend_cpu::{ReferenceDeviceMemory, ReferenceFaultPlan};
use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_core::{LinearArithmetic, ModelPlan};
use atlas_models::{
    ModelAdapter,
    qwen4::{Qwen4Adapter, Qwen4Config},
};
use atlas_runtime::{
    ActivationStoreCapacity, DeviceStoreCapacity, HostStoreCapacity, Runtime,
    RuntimeDeviceCapacity, generation_state_bytes, host_staging_bytes, qwen4_attention_layer_count,
    qwen4_fast_attention_bytes, qwen4_host_rows_bytes, resident_weight_bytes, routed_weight_bytes,
    sequence_reuse_bytes,
};
use atlas_testkit::qwen4_fixture::{tiny_config_json, write_packed_qwen4_checkpoint};

use super::support::ok;
use crate::chat::capacity::{Budget, budget_with, with_allocation_footprint, with_fast_attention};
use crate::chat::host_layers::{
    Layers, Machine, Sized, Wanted, could_hold_rows, device_budget, reserve_rows, unavailable,
};
use crate::error::CliError;

const ACTIVATION: u64 = 256 << 20;
const DEVICE_MARGIN: u64 = 1 << 30;
const HOST_MARGIN: u64 = 4 << 30;
/// Rows enough for one layer's to outweigh the tiny model's required weights.
const ROWS: u64 = 1 << 16;
const PLENTY: u64 = 1 << 40;

/// The tiny model with packed experts and three attention layers.
fn plan() -> ModelPlan {
    checkpoint().2
}

fn checkpoint() -> (tempfile::TempDir, CheckpointIndex, ModelPlan) {
    let mut json = tiny_config_json();
    json["text_config"]["hidden_size"] = serde_json::json!(32);
    json["text_config"]["moe_intermediate_size"] = serde_json::json!(16);
    json["text_config"]["shared_expert_intermediate_size"] = serde_json::json!(16);
    json["text_config"]["layer_types"] = serde_json::json!([
        "full_attention",
        "linear_attention",
        "full_attention",
        "full_attention"
    ]);
    let directory = ok(tempfile::tempdir());
    ok(write_packed_qwen4_checkpoint(directory.path(), &json));
    let config: Qwen4Config = ok(serde_json::from_value(json));
    let index = ok(CheckpointIndex::open(CheckpointSource::Manifest(
        directory.path().join("model.safetensors.index.json"),
    )));
    let plan = ok(Qwen4Adapter.build_plan(&config, &index));
    (directory, index, plan)
}

/// A runtime of that model with one layer in host memory, on the CPU reference.
fn runtime(faults: ReferenceFaultPlan) -> (tempfile::TempDir, Runtime<ReferenceDeviceMemory>) {
    let (directory, index, plan) = checkpoint();
    let capacity = ok(RuntimeDeviceCapacity::new(
        DeviceStoreCapacity::new(1 << 24),
        ActivationStoreCapacity::new(0),
    ));
    let memory = ReferenceDeviceMemory::with_reported_capacity_and_fault_plan(1 << 30, faults);
    let runtime = ok(Runtime::new(
        plan,
        index,
        HostStoreCapacity::new(1 << 24),
        capacity,
        memory,
    ));
    (directory, ok(runtime.with_host_attention_layers(1)))
}

fn wanted(layers: Layers) -> Wanted {
    Wanted {
        context_rows: ROWS,
        reuse: true,
        parking: None,
        arithmetic: LinearArithmetic::Fast,
        draft: false,
        layers,
    }
}

fn machine(device_free: u64, host_available: u64) -> Machine {
    Machine {
        device_free,
        host_available,
        memory: MemoryModel::Split,
    }
}

fn sized(plan: &ModelPlan, device: u64, layers: Layers) -> Result<Sized, CliError> {
    device_budget(plan, wanted(layers), machine(device, PLENTY), |bytes| bytes)
}

fn pinned(plan: &ModelPlan, layers: u64) -> u64 {
    ok(qwen4_host_rows_bytes(plan, ROWS, layers))
}

/// Device bytes everything but the weights takes with `layers` in host memory.
fn beside_weights(plan: &ModelPlan, layers: u64) -> u64 {
    ACTIVATION
        + DEVICE_MARGIN
        + ok(generation_state_bytes(plan, ROWS))
        + ok(sequence_reuse_bytes(plan))
        + ok(qwen4_fast_attention_bytes(plan, ROWS))
        - pinned(plan, layers)
}

/// The smallest device whose budget without layers in host memory succeeds: it
/// holds the routed weights, not yet every resident one.
fn chain_device(plan: &ModelPlan) -> u64 {
    beside_weights(plan, 0) + ok(routed_weight_bytes(plan))
}

/// The smallest device that takes the context with no layer in host memory.
fn fitting_device(plan: &ModelPlan) -> u64 {
    device_with(plan, 0)
}

/// The budget as it is sized without any layer in host memory.
fn today(plan: &ModelPlan, rows: u64, device: u64) -> Result<Budget, CliError> {
    budget_with(plan, (rows, true), device, PLENTY, MemoryModel::Split)
        .and_then(|b| with_fast_attention(plan, rows, b, LinearArithmetic::Fast))
        .and_then(|b| with_allocation_footprint(plan, b, false, |bytes| bytes))
}

/// The smallest device that takes it with `layers`, every resident weight on it.
fn device_with(plan: &ModelPlan, layers: u64) -> u64 {
    beside_weights(plan, layers) + ok(resident_weight_bytes(plan, false))
}

#[test]
fn a_context_that_fits_keeps_every_layer_on_the_device_as_before() {
    let plan = plan();
    for device in [fitting_device(&plan), fitting_device(&plan) + 1, PLENTY] {
        let before = today(&plan, ROWS, device);
        let got = ok(sized(&plan, device, Layers::Fewest));
        assert_eq!(got.host_layers, 0);
        assert_eq!(got.budget, ok(before));
    }
}

#[test]
fn the_fewest_layers_that_make_the_context_fit_go_to_host_memory() {
    let plan = plan();
    let count = qwen4_attention_layer_count(&plan);
    assert_eq!(count, 3);
    let required = ok(resident_weight_bytes(&plan, false)) - ok(routed_weight_bytes(&plan));
    assert!(pinned(&plan, 1) > required, "one layer makes room");
    let layers = |device| ok(sized(&plan, device, Layers::Fewest)).host_layers;
    assert_eq!(layers(fitting_device(&plan)), 0);
    // The window: the budget without layers succeeds, the load would not.
    for device in [chain_device(&plan), fitting_device(&plan) - 1] {
        assert!(today(&plan, ROWS, device).is_ok());
        assert_eq!(layers(device), 1);
    }
    assert!(today(&plan, ROWS, chain_device(&plan) - 1).is_err());
    assert_eq!(layers(chain_device(&plan) - 1), 1);
    for p in 1..=count {
        assert_eq!(layers(device_with(&plan, p)), p, "{p} layers");
        if p < count {
            assert_eq!(layers(device_with(&plan, p) - 1), p + 1, "{p} less a byte");
        }
    }
    let got = ok(sized(&plan, device_with(&plan, 2), Layers::Fewest));
    let state = ok(generation_state_bytes(&plan, ROWS)) + ok(sequence_reuse_bytes(&plan));
    assert_eq!(got.budget.kv_cache_bytes, state - pinned(&plan, 2));
    assert_eq!(
        got.budget.device_weight_bytes,
        ok(resident_weight_bytes(&plan, false))
    );
    assert_eq!(
        got.budget.host_bytes,
        PLENTY - pinned(&plan, 2) - HOST_MARGIN
    );
}

#[test]
fn where_no_number_of_layers_fits_the_refusal_is_the_one_without_any() {
    let plan = plan();
    let device = device_with(&plan, qwen4_attention_layer_count(&plan)) - 1;
    let without = today(&plan, ROWS, device);
    assert!(without.is_err());
    let got = sized(&plan, device, Layers::Fewest);
    assert_eq!(format!("{got:?}"), format!("{without:?}"));
}

#[test]
fn where_no_number_of_layers_fits_a_budget_that_succeeds_comes_back() {
    let plan = plan();
    // So few rows that all layers together free less than the load lacks.
    let rows = 16;
    let required = ok(resident_weight_bytes(&plan, false)) - ok(routed_weight_bytes(&plan));
    let count = qwen4_attention_layer_count(&plan);
    assert!(ok(qwen4_host_rows_bytes(&plan, rows, count)) < required);
    let device = ACTIVATION
        + DEVICE_MARGIN
        + ok(generation_state_bytes(&plan, rows))
        + ok(sequence_reuse_bytes(&plan))
        + ok(qwen4_fast_attention_bytes(&plan, rows))
        + ok(routed_weight_bytes(&plan));
    let wanted = Wanted {
        context_rows: rows,
        ..wanted(Layers::Fewest)
    };
    let got = ok(device_budget(
        &plan,
        wanted,
        machine(device, PLENTY),
        |bytes| bytes,
    ));
    assert_eq!(got.host_layers, 0);
    assert_eq!(got.budget, ok(today(&plan, rows, device)));
}

#[test]
fn unified_memory_keeps_every_layer_on_the_device() {
    let plan = plan();
    let device = chain_device(&plan) - 1;
    let unified = Machine {
        memory: MemoryModel::Unified,
        ..machine(device, PLENTY)
    };
    let got = device_budget(&plan, wanted(Layers::Fewest), unified, |bytes| bytes);
    assert!(matches!(
        got,
        Err(CliError::ResidentExpertsDoNotFit { .. } | CliError::ContextDoesNotFit { .. })
    ));
}

/// What the host keeps back beside the rows and the parked conversations.
fn kept_back(plan: &ModelPlan) -> u64 {
    HOST_MARGIN + ok(host_staging_bytes(plan))
}

fn with_ram(plan: &ModelPlan, available: u64, parking: Option<u64>) -> Result<Sized, CliError> {
    let wanted = Wanted {
        parking,
        ..wanted(Layers::Fewest)
    };
    let machine = machine(fitting_device(plan) - 1, available);
    device_budget(plan, wanted, machine, |bytes| bytes)
}

#[test]
fn the_rows_and_then_the_parked_conversations_must_fit_the_ram() {
    let plan = plan();
    let rows = pinned(&plan, 1);
    let kept = kept_back(&plan);
    for parking in [None, Some(3 << 30)] {
        let wanted = parking.unwrap_or(0);
        let enough = rows + wanted + kept;
        let got = ok(with_ram(&plan, enough, parking));
        assert_eq!(got.host_layers, 1);
        assert_eq!(got.budget.host_bytes, ok(host_staging_bytes(&plan)));
        match with_ram(&plan, enough - 1, parking) {
            Err(
                error @ CliError::HostLayersDoNotFit {
                    rows_bytes,
                    parking_bytes,
                    available,
                    reserved,
                },
            ) => {
                assert_eq!(
                    (rows_bytes, parking_bytes, available, reserved),
                    (rows, wanted, enough - 1, kept)
                );
                assert_eq!(
                    error.to_string(),
                    format!(
                        "the attention layers kept in host memory need {rows} bytes and --park-ram asks for {wanted} bytes, but {} bytes of host memory are available and {kept} of them must be kept back (pass a smaller --context or a smaller --park-ram)",
                        enough - 1
                    )
                );
            }
            other => panic!("expected the host layers refusal, got {other:?}"),
        }
    }
    // Room for the margin and no rows at all.
    assert!(matches!(
        with_ram(&plan, kept, None),
        Err(CliError::HostLayersDoNotFit { .. })
    ));
}

#[test]
fn parking_that_does_not_fit_by_itself_is_refused_as_before() {
    let plan = plan();
    let parking = 3 << 30;
    assert!(matches!(
        with_ram(&plan, parking + kept_back(&plan) - 1, Some(parking)),
        Err(CliError::ParkingDoesNotFit { .. })
    ));
}

#[test]
fn an_option_without_such_layers_says_so_beside_the_refusal() {
    let plan = plan();
    let device = chain_device(&plan) - 1;
    for option in ["--mtp-draft", "--streams above 1"] {
        // In the window the budget stays as it is; the load refuses, not it.
        for window in [chain_device(&plan), fitting_device(&plan) - 1] {
            let got = ok(sized(&plan, window, Layers::Without(option)));
            assert_eq!(got.host_layers, 0);
            assert_eq!(got.budget, ok(today(&plan, ROWS, window)));
        }
        let today = match today(&plan, ROWS, device) {
            Err(error) => error.to_string(),
            Ok(budget) => panic!("expected a refusal, got {budget:?}"),
        };
        match sized(&plan, device, Layers::Without(option)) {
            Err(error @ CliError::HostLayersUnavailable { .. }) => assert_eq!(
                error.to_string(),
                format!("{today}; attention layers in host memory are not available with {option}")
            ),
            other => panic!("expected the refusal, got {other:?}"),
        }
    }
}

#[test]
fn an_exact_number_of_layers_is_taken_even_where_everything_fits() {
    let plan = plan();
    for layers in 0..=3 {
        let got = ok(sized(&plan, PLENTY, Layers::Exactly(layers)));
        assert_eq!(got.host_layers, layers);
        let state = ok(generation_state_bytes(&plan, ROWS)) + ok(sequence_reuse_bytes(&plan));
        assert_eq!(got.budget.kv_cache_bytes, state - pinned(&plan, layers));
    }
    assert!(matches!(
        sized(&plan, PLENTY, Layers::Exactly(4)),
        Err(CliError::Runtime(_))
    ));
}

#[test]
fn a_refusal_of_the_load_says_that_the_option_has_no_such_layers() {
    let plan = plan();
    let refusal = || CliError::ResidentExpertsDoNotFit {
        required: 2,
        available: 1,
    };
    let could_hold = could_hold_rows(&plan, MemoryModel::Split);
    assert!(could_hold);
    for option in ["--mtp-draft", "--streams above 1"] {
        let got = unavailable(could_hold, option, refusal());
        assert!(matches!(got, CliError::HostLayersUnavailable { .. }));
        assert_eq!(
            got.to_string(),
            format!(
                "{}; attention layers in host memory are not available with {option}",
                refusal()
            )
        );
    }
    // Where no layer could go to host memory, and for any other error.
    let could_not = could_hold_rows(&plan, MemoryModel::Unified);
    assert!(matches!(
        unavailable(could_not, "--mtp-draft", refusal()),
        CliError::ResidentExpertsDoNotFit { .. }
    ));
    assert!(matches!(
        unavailable(could_hold, "--mtp-draft", CliError::HostMemoryUnknown),
        CliError::HostMemoryUnknown
    ));
}

#[test]
fn rows_that_cannot_be_reserved_end_the_start_with_the_figures() {
    let (_directory, rt) = runtime(ReferenceFaultPlan::new());
    let bytes = ok(qwen4_host_rows_bytes(rt.plan(), ROWS, 1));
    ok(reserve_rows(rt, 1, ROWS, 123));
    let (_directory, rt) = runtime(ReferenceFaultPlan::new().fail_allocate_on_call(2));
    match reserve_rows(rt, 1, ROWS, 123) {
        Err(error @ CliError::HostRowsNotReserved { .. }) => {
            assert_eq!(
                error.to_string(),
                format!(
                    "{bytes} bytes of pinned host memory for attention layers could not be reserved, with 123 bytes of host memory available at the start (pass a smaller --context)"
                )
            );
            assert!(std::error::Error::source(&error).is_some());
        }
        Err(other) => panic!("expected the reservation refusal, got {other:?}"),
        Ok(_) => panic!("reserved"),
    }
    // Without layers nothing is allocated, so nothing can fail.
    let (_directory, rt) = runtime(ReferenceFaultPlan::new().fail_allocate_on_call(1));
    let rt = ok(rt.with_host_attention_layers(0));
    ok(reserve_rows(rt, 0, ROWS, 123));
}

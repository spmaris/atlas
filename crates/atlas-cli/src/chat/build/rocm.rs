//! The ROCm build of a runtime: the card's memory, the budget sized for it and
//! the device opened.

use atlas_checkpoint::CheckpointIndex;
use atlas_core::ModelPlan;

#[cfg(feature = "rocm")]
use atlas_backend::DeviceDiscovery;
#[cfg(feature = "rocm")]
use atlas_backend_rocm::{ROCM_BACKEND, RocmBackend, RocmDeviceMemory};

#[cfg(feature = "rocm")]
use super::{DeviceReport, run_on, select};
use super::{Mode, Target};
#[cfg(feature = "rocm")]
use crate::chat::{
    capacity,
    host_layers::{self, Layers, Machine, Sized, Wanted},
};
use crate::error::CliError;

#[cfg(feature = "rocm")]
#[allow(
    clippy::too_many_arguments,
    reason = "each argument is a distinct input of the run"
)]
pub(super) fn run_rocm(
    target: &Target<'_>,
    plan: ModelPlan,
    checkpoint: CheckpointIndex,
    host_available: u64,
    mode: Mode<'_, '_>,
) -> Result<(), CliError> {
    let devices = match RocmBackend::new().enumerate_devices() {
        Ok(value) => value,
        Err(source) => return Err(CliError::Backend(source)),
    };
    let device = match select(&devices, ROCM_BACKEND, target.select) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    // Memory other processes held at start (the desktop) is not ours to size the store from.
    let used = match device.used_memory() {
        Some(value) => value,
        None => {
            tracing::warn!(
                "device memory in use is unavailable; sizing the device budget as if nothing were in use"
            );
            0
        }
    };
    let device_free = device.total_memory().saturating_sub(used);
    let without = match (mode.streams(), target.draft) {
        (2.., _) => Some("--streams above 1"),
        (_, Some(_)) => Some("--mtp-draft"),
        _ => None,
    };
    let wanted = Wanted {
        context_rows: target.context_rows,
        reuse: target.reuse,
        parking: target.parking_bytes,
        arithmetic: target.arithmetic,
        draft: target.draft.is_some(),
        layers: match (target.host_layers, without) {
            (Some(layers), _) => Layers::Exactly(layers),
            (None, Some(option)) => Layers::Without(option),
            (None, None) => Layers::Fewest,
        },
    };
    let machine = Machine {
        device_free,
        host_available,
        memory: device.kind().memory_model(),
    };
    let footprint = <RocmDeviceMemory as atlas_backend::DeviceMemoryBackend>::allocation_footprint;
    let Sized {
        budget,
        host_layers,
    } = host_layers::device_budget(&plan, wanted, machine, footprint)?;
    let could_hold = host_layers::could_hold_rows(&plan, machine.memory);
    let refused = |error| match without {
        Some(option) => host_layers::unavailable(could_hold, option, error),
        None => error,
    };
    let budget = mode
        .budget(&plan, target.context_rows, budget)
        .map_err(refused)?;
    let budget = capacity::with_draft(
        &plan,
        target.context_rows,
        budget,
        target.draft.map(|d| d.policy.depth),
    )
    .map_err(refused)?;
    let budget = capacity::with_prompt_chunk(
        &plan,
        (target.context_rows, mode.streams()),
        budget,
        target.arithmetic,
        target.draft.is_some(),
    )?;
    capacity::log_budget(&plan, target.context_rows, budget, host_layers);
    let report = DeviceReport::of("rocm", &device);
    let memory = match RocmDeviceMemory::open(device) {
        Ok(value) => value,
        Err(source) => return Err(CliError::Backend(source)),
    };
    let sized = Sized {
        budget,
        host_layers,
    };
    // The load may still refuse what the budget let through.
    run_on(
        plan,
        checkpoint,
        sized,
        memory,
        target,
        report,
        mode,
        host_available,
    )
    .map_err(refused)
}

#[cfg(not(feature = "rocm"))]
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors the ROCm build's signature"
)]
pub(super) fn run_rocm(
    _target: &Target<'_>,
    _plan: ModelPlan,
    _checkpoint: CheckpointIndex,
    _host_available: u64,
    _mode: Mode<'_, '_>,
) -> Result<(), CliError> {
    Err(CliError::RocmFeatureDisabled)
}

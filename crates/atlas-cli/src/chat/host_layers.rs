//! How many attention layers keep their keys and values in pinned host memory,
//! so that a context which does not fit the card starts, and the device budget
//! that goes with it.

use std::time::Instant;

use atlas_backend::{MemoryModel, ModelBackend};
use atlas_core::{LinearArithmetic, ModelPlan};
use atlas_runtime::{
    Runtime, RuntimeError, host_staging_bytes, qwen4_attention_layer_count, qwen4_host_rows_bytes,
    resident_weight_bytes,
};

use super::capacity::{
    self, Budget, beside_parking, host_margin_bytes, parking_share, with_allocation_footprint,
    with_fast_attention,
};
use crate::error::{CliError, DEVICE_SHORTAGES};

/// Which number of attention layers in host memory a run may use.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[cfg_attr(
    not(feature = "rocm"),
    allow(dead_code, reason = "only a ROCm run sizes for the device")
)]
pub enum Layers {
    /// None where the context fits the device, else the fewest that make it fit.
    Fewest,
    /// None, because this option runs without them.
    Without(&'static str),
    /// Exactly this many, whether or not everything would fit.
    Exactly(u64),
}

/// What the budget is to be sized for.
#[derive(Clone, Copy, Debug)]
pub struct Wanted {
    pub context_rows: u64,
    /// A retained sequence, whose mark is budgeted too.
    pub reuse: bool,
    /// Host bytes for parked conversations; `None` without parking.
    pub parking: Option<u64>,
    pub arithmetic: LinearArithmetic,
    /// The draft head's weights are resident too.
    pub draft: bool,
    pub layers: Layers,
}

/// What the machine offers.
#[derive(Clone, Copy, Debug)]
pub struct Machine {
    pub device_free: u64,
    /// The available RAM, parked conversations not yet taken off it.
    pub host_available: u64,
    pub memory: MemoryModel,
}

/// The device budget and the number of attention layers it puts in host memory.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Sized {
    pub budget: Budget,
    pub host_layers: u64,
}

/// Whether `error` says that the device is too small, which layers in host
/// memory may cure.
fn lacks_device_memory(error: &CliError) -> bool {
    match error {
        CliError::ContextDoesNotFit { .. } | CliError::ResidentExpertsDoNotFit { .. } => true,
        CliError::NotEnoughMemory { what, .. } => DEVICE_SHORTAGES.contains(what),
        _ => false,
    }
}

/// Whether attention rows of `plan` could be in host memory on such a machine.
pub fn could_hold_rows(plan: &ModelPlan, memory: MemoryModel) -> bool {
    memory == MemoryModel::Split
        && plan.holds_packed_experts()
        && qwen4_attention_layer_count(plan) > 0
}

/// `error` of a run with `option`, saying beside a lack of device memory, the
/// budget's or the load's, that layers in host memory are not available with it,
/// where they `could_hold` rows otherwise.
#[cfg_attr(
    not(feature = "rocm"),
    allow(dead_code, reason = "only a ROCm run sizes for the device")
)]
pub fn unavailable(could_hold: bool, option: &'static str, error: CliError) -> CliError {
    match could_hold && lacks_device_memory(&error) {
        true => CliError::HostLayersUnavailable {
            option,
            refusal: Box::new(error),
        },
        false => error,
    }
}

/// The host memory left for the weight store and parking once `rows_bytes` of
/// attention rows and the parked conversations have theirs: what the parking
/// rule then gives.
fn beside_rows(
    plan: &ModelPlan,
    available: u64,
    rows_bytes: u64,
    parking: Option<u64>,
) -> Result<u64, CliError> {
    if rows_bytes == 0 {
        return beside_parking(plan, available, parking);
    }
    let overflow = || CliError::BudgetOverflow {
        quantity: "host staging bytes",
    };
    let staging = host_staging_bytes(plan).map_err(|_| overflow())?;
    let reserved = host_margin_bytes(plan)
        .checked_add(staging)
        .ok_or_else(overflow)?;
    let parking_bytes = parking.unwrap_or(0);
    let needed = rows_bytes
        .checked_add(parking_bytes)
        .and_then(|bytes| bytes.checked_add(reserved));
    if needed.is_none_or(|needed| needed > available) {
        return Err(CliError::HostLayersDoNotFit {
            rows_bytes,
            parking_bytes,
            available,
            reserved,
        });
    }
    parking_share(plan, available - rows_bytes, parking)
}

/// The budget with `layers` attention layers in host memory: the stores, the
/// fast attention scratch and the allocator's rounding.
fn chain(
    plan: &ModelPlan,
    wanted: Wanted,
    machine: Machine,
    host_available: u64,
    layers: u64,
    footprint: fn(u64) -> u64,
) -> Result<Budget, CliError> {
    let budget = capacity::budget_with_host_layers(
        plan,
        (wanted.context_rows, wanted.reuse),
        machine.device_free,
        host_available,
        machine.memory,
        layers,
    )?;
    let budget = with_fast_attention(plan, wanted.context_rows, budget, wanted.arithmetic)?;
    with_allocation_footprint(plan, budget, wanted.draft, footprint)
}

fn pinned_bytes(plan: &ModelPlan, rows: u64, layers: u64) -> Result<u64, CliError> {
    qwen4_host_rows_bytes(plan, rows, layers)
        .map_err(|error| CliError::Runtime(RuntimeError::Generation(Box::new(error))))
}

/// Reserves the pinned rows of the `layers` attention layers the runtime keeps
/// in host memory, for `rows` rows, so that a run whose host cannot give them
/// ends at the start. `available` is the RAM found then. Nothing without layers.
pub fn reserve_rows<B: ModelBackend>(
    runtime: Runtime<B>,
    layers: u64,
    rows: u64,
    available: u64,
) -> Result<Runtime<B>, CliError> {
    if layers == 0 {
        return Ok(runtime);
    }
    let bytes = pinned_bytes(runtime.plan(), rows, layers)?;
    let started = Instant::now();
    match runtime.reserve_host_rows(rows) {
        Ok(runtime) => {
            tracing::info!(
                bytes,
                layers,
                microseconds = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX),
                "pinned host memory for attention layers reserved"
            );
            Ok(runtime)
        }
        Err(source) => Err(CliError::HostRowsNotReserved {
            bytes,
            available,
            source: Box::new(source),
        }),
    }
}

/// The device budget of a run, and the attention layers it keeps in host
/// memory. None where the budget without them succeeds and its device weight
/// budget holds every resident weight, as the load needs. Otherwise the fewest
/// with which both hold, their rows taken off the available RAM before the
/// parked conversations' share. Where no number of them does, what the run
/// without any gets: its budget or its refusal.
#[cfg_attr(
    not(feature = "rocm"),
    allow(dead_code, reason = "only a ROCm run sizes for the device")
)]
pub fn device_budget(
    plan: &ModelPlan,
    wanted: Wanted,
    machine: Machine,
    footprint: fn(u64) -> u64,
) -> Result<Sized, CliError> {
    let (rows, available) = (wanted.context_rows, machine.host_available);
    if let Layers::Exactly(host_layers) = wanted.layers {
        let pinned = pinned_bytes(plan, rows, host_layers)?;
        let host = beside_rows(plan, available, pinned, wanted.parking)?;
        let budget = chain(plan, wanted, machine, host, host_layers, footprint)?;
        return Ok(Sized {
            budget,
            host_layers,
        });
    }
    let host = beside_parking(plan, available, wanted.parking)?;
    let without_any = chain(plan, wanted, machine, host, 0, footprint).map(|budget| Sized {
        budget,
        host_layers: 0,
    });
    if let Layers::Without(option) = wanted.layers {
        let could_hold = could_hold_rows(plan, machine.memory);
        return without_any.map_err(|error| unavailable(could_hold, option, error));
    }
    if !could_hold_rows(plan, machine.memory) {
        return without_any;
    }
    let weights = resident_weight_bytes(plan, wanted.draft).map_err(CliError::Runtime)?;
    match &without_any {
        Ok(sized) if sized.budget.device_weight_bytes >= weights => return without_any,
        Err(error) if !lacks_device_memory(error) => return without_any,
        Ok(_) | Err(_) => {}
    }
    for host_layers in 1..=qwen4_attention_layer_count(plan) {
        // Whether the device holds it; the host's share does not decide that.
        match chain(plan, wanted, machine, host, host_layers, footprint) {
            Ok(budget) if budget.device_weight_bytes >= weights => {}
            Ok(_) => continue,
            Err(error) if lacks_device_memory(&error) => continue,
            Err(error) => return Err(error),
        }
        let pinned = pinned_bytes(plan, rows, host_layers)?;
        let host = beside_rows(plan, available, pinned, wanted.parking)?;
        let budget = chain(plan, wanted, machine, host, host_layers, footprint)?;
        return Ok(Sized {
            budget,
            host_layers,
        });
    }
    without_any
}

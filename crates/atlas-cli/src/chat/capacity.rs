//! Sizes the stores of a chat runtime from the machine, because every byte
//! the stores may hold must be budgeted up front: the weight stores evict
//! routed groups only under LRU pressure, never beyond their fixed capacity.

use atlas_backend::MemoryModel;
use atlas_core::ModelPlan;
use atlas_runtime::{
    generation_state_bytes, host_staging_bytes, qwen4_draft_bytes, routed_weight_bytes,
    sequence_reuse_bytes,
};

use crate::error::CliError;

pub const CONTEXT_ROWS: u64 = 4096;
/// Live activations of one token stay within a few megabytes; this is a generous bound.
const ACTIVATION_BYTES: u64 = 256 << 20;
/// Left to the driver and its allocation padding on the device.
const DEVICE_MARGIN_BYTES: u64 = 1 << 30;
/// Left to the operating system and the checkpoint readers on the host.
const HOST_MARGIN_BYTES: u64 = 4 << 30;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Budget {
    pub host_bytes: u64,
    pub device_weight_bytes: u64,
    pub activation_bytes: u64,
    pub kv_cache_bytes: u64,
}

/// Splits the memory the machine offers into the four budgets.
///
/// `device_free` is what the device has free for this process (its total minus what other
/// processes held at start); `host_available` is the host
/// memory that may still be used. When the memory is `Unified` the device draws
/// on host memory (CPU reference, integrated GPU): the host store then only
/// stages weights (it is sized to `host_staging_bytes`, valid under the LRU
/// policy chat runs with) and the device store gets all the rest.
#[cfg(test)]
pub fn budget(
    plan: &ModelPlan,
    context_rows: u64,
    device_free: u64,
    host_available: u64,
    memory: MemoryModel,
) -> Result<Budget, CliError> {
    budget_with(
        plan,
        (context_rows, false),
        device_free,
        host_available,
        memory,
    )
}

/// [`budget`], with `reuse` adding the bytes a retained sequence's mark holds.
pub fn budget_with(
    plan: &ModelPlan,
    (context_rows, reuse): (u64, bool),
    device_free: u64,
    host_available: u64,
    memory: MemoryModel,
) -> Result<Budget, CliError> {
    let host_usable = match host_available.checked_sub(HOST_MARGIN_BYTES) {
        Some(value) => value,
        None => {
            return Err(CliError::NotEnoughMemory {
                what: "host memory",
                available: host_available,
                margin: HOST_MARGIN_BYTES,
            });
        }
    };
    let (host_bytes, device_bytes) = match memory {
        MemoryModel::Split => (host_usable, device_free),
        MemoryModel::Unified => {
            let staging = match host_staging_bytes(plan) {
                Ok(value) => value,
                Err(_) => {
                    return Err(CliError::BudgetOverflow {
                        quantity: "host staging bytes",
                    });
                }
            };
            match host_usable.checked_sub(staging) {
                Some(rest) => (staging, rest.min(device_free)),
                None => {
                    return Err(CliError::NotEnoughMemory {
                        what: "host memory",
                        available: host_usable,
                        margin: staging,
                    });
                }
            }
        }
    };
    // Compressed and indexed layers cache pre-pool and compressed rows as well, and Qwen4 keeps
    // recurrent states; the runtime sizes them, so the budget asks it.
    let mark_bytes = if reuse {
        sequence_reuse_bytes(plan)
    } else {
        Ok(0)
    };
    let kv_cache_bytes = match generation_state_bytes(plan, context_rows)
        .and_then(|state| Ok((state, mark_bytes?)))
        .map(|(state, mark)| state.checked_add(mark))
    {
        Ok(Some(value)) => value,
        Ok(None) => {
            return Err(CliError::BudgetOverflow {
                quantity: "KV cache bytes",
            });
        }
        Err(_) => {
            return Err(CliError::BudgetOverflow {
                quantity: "KV cache bytes",
            });
        }
    };
    let reserved = match ACTIVATION_BYTES
        .checked_add(kv_cache_bytes)
        .and_then(|sum| sum.checked_add(DEVICE_MARGIN_BYTES))
    {
        Some(value) => value,
        None => {
            return Err(CliError::BudgetOverflow {
                quantity: "device reservations",
            });
        }
    };
    let fixed = ACTIVATION_BYTES + DEVICE_MARGIN_BYTES;
    let device_weight_bytes = match device_bytes.checked_sub(reserved) {
        Some(value) => value,
        None if device_bytes > fixed => {
            return Err(CliError::ContextDoesNotFit {
                rows: context_rows,
                state_bytes: kv_cache_bytes,
                available: device_bytes - fixed,
            });
        }
        None => {
            return Err(CliError::NotEnoughMemory {
                what: "device memory",
                available: device_bytes,
                margin: reserved,
            });
        }
    };
    // A 4-bit expert pack runs with every expert resident and never evicts: a
    // device store that cannot hold them all is refused.
    if plan.holds_packed_experts() {
        let required = match routed_weight_bytes(plan) {
            Ok(value) => value,
            Err(_) => {
                return Err(CliError::BudgetOverflow {
                    quantity: "routed weight bytes",
                });
            }
        };
        if device_weight_bytes < required {
            return Err(CliError::ResidentExpertsDoNotFit {
                required,
                available: device_weight_bytes,
            });
        }
    }
    Ok(Budget {
        host_bytes,
        device_weight_bytes,
        activation_bytes: ACTIVATION_BYTES,
        kv_cache_bytes,
    })
}

/// Reports the budgets a runtime is built with, and what one routed expert
/// takes of the weight stores.
pub fn log_budget(plan: &ModelPlan, context_rows: u64, budget: Budget) {
    let experts: usize = plan
        .operations()
        .iter()
        .filter_map(|operation| operation.routed_weight_groups())
        .map(|routed| routed.candidates().len())
        .sum();
    tracing::info!(
        plan = plan.name(),
        context_rows,
        host_bytes = budget.host_bytes,
        device_weight_bytes = budget.device_weight_bytes,
        activation_bytes = budget.activation_bytes,
        state_bytes = budget.kv_cache_bytes,
        routed_experts = experts,
        routed_bytes = routed_weight_bytes(plan).ok(),
        "memory budget"
    );
}

pub fn parse_mem_available(meminfo: &str) -> Option<u64> {
    for line in meminfo.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let Some(number) = rest.trim().strip_suffix("kB") else {
                return None;
            };
            return match number.trim().parse::<u64>() {
                Ok(kilobytes) => kilobytes.checked_mul(1024),
                Err(_) => None,
            };
        }
    }
    None
}

pub fn available_host_bytes() -> Result<u64, CliError> {
    match std::fs::read_to_string("/proc/meminfo") {
        Ok(text) => match parse_mem_available(&text) {
            Some(value) => Ok(value),
            None => Err(CliError::HostMemoryUnknown),
        },
        Err(_) => Err(CliError::HostMemoryUnknown),
    }
}

/// `budget` with the bytes a drafting generation of up to `depth` drafted
/// rows per walk holds besides its state moved from the weight store to the
/// KV store; unchanged without drafting (`None`).
pub fn with_draft(
    plan: &ModelPlan,
    rows: u64,
    budget: Budget,
    depth: Option<u32>,
) -> Result<Budget, CliError> {
    let Some(depth) = depth else {
        return Ok(budget);
    };
    let extra = qwen4_draft_bytes(plan, rows, depth).map_err(|_| CliError::BudgetOverflow {
        quantity: "draft bytes",
    })?;
    let Some(device_weight_bytes) = budget.device_weight_bytes.checked_sub(extra) else {
        return Err(CliError::NotEnoughMemory {
            what: "device memory for drafting",
            available: budget.device_weight_bytes,
            margin: extra,
        });
    };
    let kv_cache_bytes =
        budget
            .kv_cache_bytes
            .checked_add(extra)
            .ok_or(CliError::BudgetOverflow {
                quantity: "KV cache bytes",
            })?;
    Ok(Budget {
        device_weight_bytes,
        kv_cache_bytes,
        ..budget
    })
}

/// Refuses `--mtp-draft` for a plan without a multi-token-prediction head.
pub fn check_draft(plan: &ModelPlan) -> Result<(), CliError> {
    if plan.draft_operations().is_empty() {
        return Err(CliError::DraftUnavailable(
            "a Qwen4 checkpoint with its multi-token-prediction weights",
        ));
    }
    Ok(())
}

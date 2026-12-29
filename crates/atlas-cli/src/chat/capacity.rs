//! Sizes the stores of a chat runtime from the machine, because every byte
//! the stores may hold must be budgeted up front: the weight stores evict
//! routed groups only under LRU pressure, never beyond their fixed capacity.

use atlas_backend::MemoryModel;
use atlas_core::{LinearArithmetic, ModelPlan};
use atlas_runtime::{
    GenerationError, LARGE_PROMPT_CHUNK_ROWS, PAYLOAD_BUFFER_BYTES, PROMPT_CHUNK_ROWS,
    device_weight_bytes_within, generation_state_bytes, host_staging_bytes, qwen4_draft_bytes,
    qwen4_fast_attention_bytes, qwen4_host_attention_layers, qwen4_host_rows_bytes,
    qwen4_streams_bytes_with, resident_weight_bytes, routed_weight_bytes, sequence_reuse_bytes,
};

use crate::error::{
    CliError, DEVICE_MEMORY, DEVICE_MEMORY_FOR_DRAFTING, DEVICE_MEMORY_FOR_FAST_ATTENTION,
};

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
    /// The backend's scratch for fast attention, beside the stores.
    pub fast_attention_bytes: u64,
    /// Prompt rows walked together, which the KV store has room for.
    pub prompt_chunk_rows: u64,
}

/// Host memory the store must leave. Experts read ahead of their use, and the
/// buffers kept for the next reads, lie beside the store for as long as the
/// model runs, so a plan that pages them leaves `PAYLOAD_BUFFER_BYTES` for them
/// as well.
pub(super) fn host_margin_bytes(plan: &ModelPlan) -> u64 {
    match plan.pages_experts() {
        true => HOST_MARGIN_BYTES + PAYLOAD_BUFFER_BYTES,
        false => HOST_MARGIN_BYTES,
    }
}

/// `budget` with a device weight store whose allocations, each counted as
/// `footprint` of its length, fit the bytes the store was given. Packed experts
/// are all resident or refused, so their budget stays as it is.
#[cfg_attr(
    not(feature = "rocm"),
    allow(dead_code, reason = "the CPU reference allocates what is asked for")
)]
pub fn with_allocation_footprint(
    plan: &ModelPlan,
    budget: Budget,
    draft: bool,
    footprint: fn(u64) -> u64,
) -> Result<Budget, CliError> {
    if !plan.pages_experts() {
        return Ok(budget);
    }
    match device_weight_bytes_within(plan, draft, budget.device_weight_bytes, footprint) {
        Ok(device_weight_bytes) => Ok(Budget {
            device_weight_bytes,
            ..budget
        }),
        Err(_) => Err(CliError::BudgetOverflow {
            quantity: "device allocations",
        }),
    }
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
    sequence: (u64, bool),
    device_free: u64,
    host_available: u64,
    memory: MemoryModel,
) -> Result<Budget, CliError> {
    budget_with_host_layers(plan, sequence, device_free, host_available, memory, 0)
}

/// [`budget_with`] when the last `host_layers` attention layers keep their keys
/// and values in host memory, which the device then does not reserve.
pub(super) fn budget_with_host_layers(
    plan: &ModelPlan,
    (context_rows, reuse): (u64, bool),
    device_free: u64,
    host_available: u64,
    memory: MemoryModel,
    host_layers: u64,
) -> Result<Budget, CliError> {
    let host_margin = host_margin_bytes(plan);
    let host_usable = match host_available.checked_sub(host_margin) {
        Some(value) => value,
        None => {
            return Err(CliError::NotEnoughMemory {
                what: "host memory",
                available: host_available,
                margin: host_margin,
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
    let device_state_bytes = generation_state_bytes(plan, context_rows).and_then(|state| {
        let host = qwen4_host_rows_bytes(plan, context_rows, host_layers)?;
        // The state counts the rows of every layer, the host's among them.
        state
            .checked_sub(host)
            .ok_or(GenerationError::AccountingOverflow {
                quantity: "Qwen4 state bytes",
            })
    });
    let kv_cache_bytes = match device_state_bytes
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
                what: DEVICE_MEMORY,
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
        fast_attention_bytes: 0,
        prompt_chunk_rows: PROMPT_CHUNK_ROWS,
    })
}

/// The host memory left for everything else once parked conversations may take
/// `parking` bytes of the `available` ones; all of it without parking. Refused
/// when the margin and the weight staging no longer fit beside them.
pub fn beside_parking(
    plan: &ModelPlan,
    available: u64,
    parking: Option<u64>,
) -> Result<u64, CliError> {
    let left = parking_share(plan, available, parking)?;
    if let Some(wanted) = parking {
        tracing::info!(
            parking_bytes = wanted,
            host_available = available,
            "idle conversations are kept in host memory"
        );
    }
    Ok(left)
}

/// [`beside_parking`] without its log line, for a second sizing of one run.
pub(super) fn parking_share(
    plan: &ModelPlan,
    available: u64,
    parking: Option<u64>,
) -> Result<u64, CliError> {
    let Some(wanted) = parking else {
        return Ok(available);
    };
    let overflow = CliError::BudgetOverflow {
        quantity: "host staging bytes",
    };
    let staging = match host_staging_bytes(plan) {
        Ok(value) => value,
        Err(_) => return Err(overflow),
    };
    let Some(reserved) = host_margin_bytes(plan).checked_add(staging) else {
        return Err(overflow);
    };
    let free = available.saturating_sub(reserved);
    if wanted > free {
        return Err(CliError::ParkingDoesNotFit {
            wanted,
            available: free,
            reserved,
        });
    }
    Ok(available - wanted)
}

/// Reports the budgets a runtime is built with, the attention layers whose rows
/// are in pinned host memory, and what one routed expert takes of the weight
/// stores.
pub fn log_budget(plan: &ModelPlan, context_rows: u64, budget: Budget, host_layers: u64) {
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
        fast_attention_bytes = budget.fast_attention_bytes,
        prompt_chunk_rows = budget.prompt_chunk_rows,
        routed_experts = experts,
        routed_bytes = routed_weight_bytes(plan).ok(),
        host_attention_layers = host_layers,
        host_attention_layer_numbers = ?qwen4_host_attention_layers(plan, host_layers)
            .unwrap_or_default(),
        host_attention_bytes = qwen4_host_rows_bytes(plan, context_rows, host_layers).ok(),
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
            what: DEVICE_MEMORY_FOR_DRAFTING,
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

/// `budget` with the scratch the ROCm backend's fast attention keeps for
/// sequences of `rows` rows taken from the weight store; unchanged in precise
/// arithmetic and for plans without such attention. A CPU run keeps none.
#[cfg_attr(
    not(feature = "rocm"),
    allow(dead_code, reason = "the CPU reference has no such scratch")
)]
pub fn with_fast_attention(
    plan: &ModelPlan,
    rows: u64,
    budget: Budget,
    arithmetic: LinearArithmetic,
) -> Result<Budget, CliError> {
    if arithmetic != LinearArithmetic::Fast {
        return Ok(budget);
    }
    let overflow = |quantity| CliError::BudgetOverflow { quantity };
    let bytes = qwen4_fast_attention_bytes(plan, rows)
        .map_err(|_| overflow("fast attention scratch bytes"))?;
    let Some(device_weight_bytes) = budget.device_weight_bytes.checked_sub(bytes) else {
        return Err(CliError::NotEnoughMemory {
            what: DEVICE_MEMORY_FOR_FAST_ATTENTION,
            available: budget.device_weight_bytes,
            margin: bytes,
        });
    };
    if plan.holds_packed_experts() {
        let required = routed_weight_bytes(plan).map_err(|_| overflow("routed weight bytes"))?;
        if device_weight_bytes < required {
            return Err(CliError::ResidentExpertsDoNotFit {
                required,
                available: device_weight_bytes,
            });
        }
    }
    Ok(Budget {
        device_weight_bytes,
        fast_attention_bytes: bytes,
        ..budget
    })
}

/// `budget` with room for prompt chunks of `LARGE_PROMPT_CHUNK_ROWS` moved from
/// the weight store to the KV store. Unchanged, with `PROMPT_CHUNK_ROWS`, without
/// fast arithmetic or resident experts, where such chunks gain nothing, and when
/// they do not fit beside the weights.
#[cfg_attr(
    not(feature = "rocm"),
    allow(dead_code, reason = "the CPU reference reads chunks of the usual size")
)]
pub fn with_prompt_chunk(
    plan: &ModelPlan,
    (rows, streams): (u64, u64),
    budget: Budget,
    arithmetic: LinearArithmetic,
    draft: bool,
) -> Result<Budget, CliError> {
    if arithmetic != LinearArithmetic::Fast || !plan.holds_packed_experts() {
        return Ok(budget);
    }
    let overflow = |quantity| CliError::BudgetOverflow { quantity };
    let bytes = |chunk| {
        qwen4_streams_bytes_with(plan, streams.max(1), rows, chunk)
            .map_err(|_| overflow("prompt chunk bytes"))
    };
    let extra = bytes(LARGE_PROMPT_CHUNK_ROWS)?.saturating_sub(bytes(PROMPT_CHUNK_ROWS)?);
    let weights =
        resident_weight_bytes(plan, draft).map_err(|_| overflow("resident weight bytes"))?;
    let left = budget.device_weight_bytes.saturating_sub(extra);
    if left < weights {
        tracing::warn!(
            prompt_chunk_rows = PROMPT_CHUNK_ROWS,
            wanted_rows = LARGE_PROMPT_CHUNK_ROWS,
            extra_bytes = extra,
            spare_bytes = budget.device_weight_bytes.saturating_sub(weights),
            "large prompt chunks do not fit the device; prompts are read in smaller ones"
        );
        return Ok(budget);
    }
    let kv_cache_bytes = match budget.kv_cache_bytes.checked_add(extra) {
        Some(value) => value,
        None => return Err(overflow("KV cache bytes")),
    };
    tracing::info!(
        prompt_chunk_rows = LARGE_PROMPT_CHUNK_ROWS,
        extra_bytes = extra,
        spare_bytes = left - weights,
        "prompts are read in large chunks"
    );
    Ok(Budget {
        device_weight_bytes: left,
        kv_cache_bytes,
        prompt_chunk_rows: LARGE_PROMPT_CHUNK_ROWS,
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

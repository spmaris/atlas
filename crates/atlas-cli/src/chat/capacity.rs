use atlas_core::{AttentionPlan, ModelPlan, OperationKind, StoredDType};
use atlas_runtime::{KvCacheGeometry, KvCacheRole};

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

fn kv_bytes_per_row(plan: &ModelPlan) -> Result<u64, CliError> {
    let mut total = 0_u64;
    for operation in plan.operations() {
        let layer = match operation.kind() {
            OperationKind::Attention { layer } => *layer,
            _ => continue,
        };
        let (role, heads, head_dimension) = match operation.attention() {
            Some(AttentionPlan::DensePrefix(dense)) => (
                KvCacheRole::KeyAndValuePlanes,
                dense.heads(),
                dense.head_dimension(),
            ),
            Some(AttentionPlan::LatentSink(latent)) if latent.is_window_only() => {
                (KvCacheRole::KeyValue, 1, latent.head_dimension())
            }
            _ => continue,
        };
        let geometry =
            KvCacheGeometry::new(layer, role, 1, heads, head_dimension, StoredDType::F32);
        let bytes = match geometry.total_bytes() {
            Ok(value) => value,
            Err(_) => {
                return Err(CliError::BudgetOverflow {
                    quantity: "KV bytes per row",
                });
            }
        };
        total = match total.checked_add(bytes) {
            Some(value) => value,
            None => {
                return Err(CliError::BudgetOverflow {
                    quantity: "KV bytes per row",
                });
            }
        };
    }
    Ok(total)
}

/// Splits the memory the machine offers into the four budgets.
pub fn budget(
    plan: &ModelPlan,
    device_total: u64,
    host_available: u64,
    shared: bool,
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
    let (host_bytes, device_bytes) = if shared {
        (host_usable / 2, (host_usable / 2).min(device_total))
    } else {
        (host_usable, device_total)
    };
    let per_row = match kv_bytes_per_row(plan) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let kv_cache_bytes = match per_row.checked_mul(CONTEXT_ROWS) {
        Some(value) => value,
        None => {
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
    let device_weight_bytes = match device_bytes.checked_sub(reserved) {
        Some(value) => value,
        None => {
            return Err(CliError::NotEnoughMemory {
                what: "device memory",
                available: device_bytes,
                margin: reserved,
            });
        }
    };
    Ok(Budget {
        host_bytes,
        device_weight_bytes,
        activation_bytes: ACTIVATION_BYTES,
        kv_cache_bytes,
    })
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

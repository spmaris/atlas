//! The device scratch of the fast routed experts.

use super::*;
use atlas_backend::MAX_LARGE_ROUTED_ROWS;

/// Slots of one tile of the fast kernels, and the bytes of its table entry.
const TILE_SLOTS: u64 = 16;
const TILE_ENTRY_BYTES: u64 = 8;

/// Bytes the fast kernels may need for `MAX_LARGE_ROUTED_ROWS` rows of `top_k`
/// experts out of `candidates`, over matrices of at most `columns` inputs: one
/// table entry and one F16 copy of 16 activation vectors per tile. An expert of
/// n slots makes ceil(n / 16) tiles. The native kernel checks the same figure
/// for the rows of each call.
fn fast_experts_bytes(top_k: usize, columns: u64, candidates: u32) -> Option<u64> {
    let slots = (MAX_LARGE_ROUTED_ROWS as u64).checked_mul(top_k as u64)?;
    let experts = u64::from(candidates).min(slots);
    let spare = experts.checked_mul(TILE_SLOTS - 1)?;
    let tiles = (slots.checked_add(spare)? / TILE_SLOTS).min(slots);
    let table = tiles
        .checked_mul(TILE_ENTRY_BYTES)?
        .checked_next_multiple_of(16)?;
    let tile = columns.checked_mul(TILE_SLOTS * 2)?;
    tiles.checked_mul(tile)?.checked_add(table)
}

impl RocmDeviceMemory {
    /// The scratch and its size, allocated on the first call, grown when a
    /// larger geometry asks, and freed with the backend. `None` when the device
    /// cannot hold it; the caller then computes exactly.
    pub(super) fn fast_experts_scratch(
        &mut self,
        top_k: usize,
        columns: u64,
        candidates: u32,
    ) -> Option<(*mut c_void, u64)> {
        let bytes = fast_experts_bytes(top_k, columns, candidates)?;
        let fits = matches!(&self.fast_experts_scratch, Some(a) if a.byte_len >= bytes && a.resource.is_some());
        if !fits {
            if let Some(mut old) = self.fast_experts_scratch.take()
                && old.resource.is_some()
                && let Err(error) = self.release_device_allocation(&mut old)
            {
                tracing::warn!(%error, "fast expert scratch not released; computing precisely");
                return None;
            }
            match self.allocate_device_bytes(bytes) {
                Ok(allocation) => self.fast_experts_scratch = Some(allocation),
                Err(error) => {
                    tracing::warn!(%error, "no fast expert scratch; computing precisely");
                    return None;
                }
            }
        }
        match &self.fast_experts_scratch {
            Some(RocmAllocation {
                byte_len,
                resource: Some(resource),
                ..
            }) => Some((resource.pointer, *byte_len)),
            _ => None,
        }
    }

    /// Calls so far in the process that ran the fast routed-expert kernels.
    #[must_use]
    pub fn fast_experts_engaged(&self) -> u64 {
        // SAFETY: a process-wide counter read without arguments.
        unsafe { ffi::atlas_hip_qwen4_wmma_experts_engaged_v1() }
    }
}

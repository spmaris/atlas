//! Attention in fast arithmetic, and the device scratch it keeps.

use super::chunk::SelectionArgument;
use super::rows::{AttentionRowArgument, count};
use super::*;
use atlas_core::LinearArithmetic;

/// Cache rows per selected group; the native kernel serves no other ratio, and
/// unselected attention does not depend on it.
const GROUP_ROWS: u64 = 4;

/// The scratch holds a copy of the cache rows in use and grows in steps of this
/// many rows.
const SCRATCH_STEP_ROWS: u64 = 4096;

/// Most tokens of one native pass; the native kernel cuts longer calls.
const PASS_ROWS: u64 = 512;

// Native contract as in `super::rows`.
unsafe extern "C" {
    fn atlas_hip_fast_attention_scratch_v1(
        rows: u64,
        end: u64,
        heads: u64,
        kv_heads: u64,
        head_dim: u64,
        ratio: u64,
    ) -> u64;
    fn atlas_hip_fast_attention_engaged_v1() -> u64;
    fn atlas_hip_fast_attention_sequence_v1(
        rows: *const AttentionRowArgument,
        selections: *const SelectionArgument,
        used: u32,
        ratio: u64,
        norm_query: *const c_void,
        norm_query_offset: u64,
        norm_key: *const c_void,
        norm_key_offset: u64,
        heads: u64,
        kv_heads: u64,
        head_dim: u64,
        rotary_dim: u64,
        epsilon: f32,
        rope_base: f32,
        scale: f32,
        max_context: u64,
        dtype: u32,
        bf16_rounding: u32,
        scratch: *mut c_void,
        scratch_bytes: u64,
    ) -> i32;
}

/// Computes tokens of one sequence with the fast kernels. `Ok(false)` when they
/// do not serve the call (exact arithmetic, another shape, no scratch); nothing
/// has run then and the caller computes exactly.
///
/// # Safety
///
/// `rows`, and `selections` with one entry per row, must hold validated operands
/// of consecutive positions of one cache, as the exact sequence calls require,
/// and those operands must stay borrowed for the call.
pub(super) unsafe fn attention(
    memory: &mut RocmDeviceMemory,
    norms: &GroupedAttentionNorms<'_, RocmAllocation>,
    g: &GroupedAttentionGeometry,
    rows: &[AttentionRowArgument],
    selections: Option<(&[SelectionArgument], u64)>,
) -> Result<bool, BackendError> {
    if memory.linear_arithmetic != LinearArithmetic::Fast {
        return Ok(false);
    }
    let (lists, ratio) = match selections {
        Some((lists, ratio)) if lists.len() == rows.len() => (lists.as_ptr(), ratio),
        Some(_) => return Ok(false),
        None => (std::ptr::null(), GROUP_ROWS),
    };
    let Some(last) = rows.last() else {
        return Ok(false);
    };
    let used = count(rows.len(), NumericalPrimitive::GroupedAttention)?;
    let Some((scratch, scratch_bytes)) = memory.fast_attention_scratch(g, last.position, ratio)
    else {
        return Ok(false);
    };
    let (query_norm, key_norm) = (source(&norms.query)?, source(&norms.key)?);
    bind_device(memory.ordinal)?;
    let dtype = if g.weight_dtype() == StoredDType::F32 {
        1
    } else {
        2
    };
    // SAFETY: the caller guarantees the rows and lists; the norms are validated with them, and
    // the scratch is device memory of the stated size that only these ordered launches use.
    let value = unsafe {
        atlas_hip_fast_attention_sequence_v1(
            rows.as_ptr(),
            lists,
            used,
            ratio,
            query_norm,
            norms.query.offset(),
            key_norm,
            norms.key.offset(),
            g.heads(),
            g.kv_heads(),
            g.head_dim(),
            g.rotary_dim(),
            g.epsilon(),
            g.rope_base(),
            (g.head_dim() as f64).powf(-0.5) as f32,
            g.max_context(),
            dtype,
            u32::from(numerical::rounds_to_bf16(g.precision())),
            scratch,
            scratch_bytes,
        )
    };
    status(Primitive::GroupedAttention, Stage::Execute, value)?;
    Ok(true)
}

impl RocmDeviceMemory {
    /// The scratch and its size for calls up to cache row `last`, allocated on
    /// the first call, grown when the context does, and freed with the backend.
    /// `None` when the kernels do not serve the shape or the device cannot hold
    /// the scratch.
    fn fast_attention_scratch(
        &mut self,
        g: &GroupedAttentionGeometry,
        last: u64,
        ratio: u64,
    ) -> Option<(*mut c_void, u64)> {
        let end = last
            .checked_add(1)?
            .checked_next_multiple_of(SCRATCH_STEP_ROWS)?;
        // SAFETY: arithmetic on plain numbers and a query of the device's type.
        let bytes = unsafe {
            atlas_hip_fast_attention_scratch_v1(
                PASS_ROWS,
                end,
                g.heads(),
                g.kv_heads(),
                g.head_dim(),
                ratio,
            )
        };
        if bytes == 0 {
            return None;
        }
        let fits = matches!(&self.fast_attention_scratch, Some(a) if a.byte_len >= bytes && a.resource.is_some());
        if !fits {
            if let Some(mut old) = self.fast_attention_scratch.take()
                && old.resource.is_some()
                && let Err(error) = self.release_device_allocation(&mut old)
            {
                tracing::warn!(%error, "fast attention scratch not released; computing precisely");
                return None;
            }
            match self.allocate_device_bytes(bytes) {
                Ok(allocation) => self.fast_attention_scratch = Some(allocation),
                Err(error) => {
                    tracing::warn!(%error, "no fast attention scratch; computing precisely");
                    return None;
                }
            }
        }
        match &self.fast_attention_scratch {
            Some(RocmAllocation {
                byte_len,
                resource: Some(resource),
                ..
            }) => Some((resource.pointer, *byte_len)),
            _ => None,
        }
    }

    /// Calls so far in the process that ran the fast attention kernels.
    #[must_use]
    pub fn fast_attention_engaged(&self) -> u64 {
        // SAFETY: a process-wide counter read without arguments.
        unsafe { atlas_hip_fast_attention_engaged_v1() }
    }
}

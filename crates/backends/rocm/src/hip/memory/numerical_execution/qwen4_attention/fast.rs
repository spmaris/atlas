//! Attention in fast arithmetic, and the device scratch it keeps.

use super::chunk::SelectionArgument;
use super::rows::{AttentionRowArgument, count};
use super::*;
use atlas_backend::{
    FAST_ATTENTION_GROUP_ROWS, FAST_ATTENTION_PASS_ROWS, FAST_ATTENTION_SCRATCH_STEP_ROWS,
    fast_attention_scratch_bytes,
};
use atlas_core::LinearArithmetic;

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
/// do not serve the call (exact arithmetic, another shape or card); nothing
/// has run then and the caller computes exactly. An error without their
/// scratch, so that a lack of memory never changes the arithmetic.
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
        None => (std::ptr::null(), FAST_ATTENTION_GROUP_ROWS),
    };
    if rows.is_empty() {
        return Ok(false);
    }
    let used = count(rows.len(), NumericalPrimitive::GroupedAttention)?;
    let Some((scratch, scratch_bytes)) = memory.fast_attention_scratch(g, ratio)? else {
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
    /// The scratch and its size for calls over a cache of `g.max_context()`
    /// rows, which every validated position lies below. The first call
    /// allocates it for that whole capacity; it is replaced only for a larger
    /// one and freed with the backend.
    /// `None` only when the kernels do not serve the shape or the card. An
    /// error when the scratch cannot be allocated or the smaller one not
    /// released, and the next call tries again; and when the kernels want
    /// another size than `fast_attention_scratch_bytes`, which the device
    /// budget is made from.
    fn fast_attention_scratch(
        &mut self,
        g: &GroupedAttentionGeometry,
        ratio: u64,
    ) -> Result<Option<(*mut c_void, u64)>, BackendError> {
        let overflow = || BackendError::NumericalGeometry {
            primitive: NumericalPrimitive::GroupedAttention,
            reason: NumericalGeometryFailure::Overflow,
        };
        let rows = g.max_context();
        let budgeted =
            fast_attention_scratch_bytes(rows, g.heads(), g.kv_heads(), g.head_dim(), ratio)
                .ok_or_else(overflow)?;
        let bytes = self.native_fast_attention_scratch_bytes(
            rows,
            g.heads(),
            g.kv_heads(),
            g.head_dim(),
            ratio,
        );
        // The kernels also answer 0 on a device without the matrix instructions.
        if bytes == 0 {
            return Ok(None);
        }
        if bytes != budgeted {
            return Err(BackendError::NumericalSpan {
                operand: NumericalOperand::State,
                expected: budgeted,
                actual: bytes,
            });
        }
        let fits = matches!(&self.fast_attention_scratch, Some(a) if a.byte_len >= bytes && a.resource.is_some());
        if !fits {
            if let Some(mut old) = self.fast_attention_scratch.take()
                && old.resource.is_some()
                && let Err(source) = self
                    .injected_scratch_fault(DeviceMemoryOperation::Release)
                    .and_then(|()| self.release_device_allocation(&mut old))
            {
                let byte_len = old.byte_len;
                // A free that never ran leaves the copy ours, for a later call.
                if old.resource.is_some() {
                    self.fast_attention_scratch = Some(old);
                }
                return Err(BackendError::PromptAttentionCopy {
                    byte_len,
                    operation: DeviceMemoryOperation::Release,
                    source: Box::new(source),
                });
            }
            match self
                .injected_scratch_fault(DeviceMemoryOperation::Allocate)
                .and_then(|()| self.allocate_device_bytes(bytes))
            {
                Ok(allocation) => self.fast_attention_scratch = Some(allocation),
                Err(source) => {
                    return Err(BackendError::PromptAttentionCopy {
                        byte_len: bytes,
                        operation: DeviceMemoryOperation::Allocate,
                        source: Box::new(source),
                    });
                }
            }
        }
        match &self.fast_attention_scratch {
            Some(RocmAllocation {
                byte_len,
                resource: Some(resource),
                ..
            }) => Ok(Some((resource.pointer, *byte_len))),
            _ => Err(BackendError::AllocationAlreadyReleased {
                device: self.device.id(),
            }),
        }
    }

    /// Makes the next allocation or release of the scratch fail once, as
    /// `operation` says, for tests of that error.
    #[doc(hidden)]
    pub fn fail_next_fast_attention_scratch(&self, operation: DeviceMemoryOperation) {
        self.fast_attention_scratch_fault.set(Some(operation));
    }

    fn injected_scratch_fault(&self, operation: DeviceMemoryOperation) -> Result<(), BackendError> {
        if self.fast_attention_scratch_fault.get() != Some(operation) {
            return Ok(());
        }
        self.fast_attention_scratch_fault.set(None);
        Err(BackendError::HipMemoryStatus {
            operation,
            status: -1,
            name: "InjectedFault".to_owned(),
            message: "a test asked for this failure".to_owned(),
        })
    }

    /// The scratch the native kernels want for sequences of up to `rows` cache
    /// positions; 0 when they do not serve the shape on this device. Public for
    /// the test that holds `fast_attention_scratch_bytes` equal to it.
    #[doc(hidden)]
    #[must_use]
    pub fn native_fast_attention_scratch_bytes(
        &self,
        rows: u64,
        heads: u64,
        kv_heads: u64,
        head_dim: u64,
        ratio: u64,
    ) -> u64 {
        let Some(end) = rows.checked_next_multiple_of(FAST_ATTENTION_SCRATCH_STEP_ROWS) else {
            return 0;
        };
        // SAFETY: arithmetic on plain numbers and a query of the device's type.
        unsafe {
            atlas_hip_fast_attention_scratch_v1(
                FAST_ATTENTION_PASS_ROWS,
                end,
                heads,
                kv_heads,
                head_dim,
                ratio,
            )
        }
    }

    /// Bytes of the fast attention scratch now held, 0 for none. Public for
    /// tests.
    #[doc(hidden)]
    #[must_use]
    pub fn held_fast_attention_scratch_bytes(&self) -> u64 {
        match &self.fast_attention_scratch {
            Some(RocmAllocation {
                byte_len,
                resource: Some(_),
                ..
            }) => *byte_len,
            _ => 0,
        }
    }

    /// Calls so far in the process that ran the fast attention kernels.
    #[must_use]
    pub fn fast_attention_engaged(&self) -> u64 {
        // SAFETY: a process-wide counter read without arguments.
        unsafe { atlas_hip_fast_attention_engaged_v1() }
    }
}

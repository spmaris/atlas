//! The fast shared-expert tail over a prompt chunk: GLU, int8 down product and gated add.

use super::fast_linear::{FAST_LINEAR_MIN_INPUTS, FAST_LINEAR_SCRATCH_BYTES};
use super::qwen4_linear::{bf16, scales_source};
use super::*;
use atlas_core::{ActivationPrecision, LinearArithmetic};

impl RocmDeviceMemory {
    /// Runs the tail of an int8 shared expert on the fast kernel. `false` means
    /// nothing was launched and the exact kernel has to run. `sources` holds
    /// every token's gate, up, base and logit, `offsets` theirs and then the
    /// outputs'. The caller must have validated every span, as for the exact
    /// entry.
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors the exact entry's arguments"
    )]
    pub(super) fn try_fast_glu_linear_gated_add_rows(
        &mut self,
        sources: &[Vec<*const c_void>; 4],
        offsets: &[Vec<u64>; 5],
        outputs: &[*mut c_void],
        weights: &DeviceAllocationView<'_, RocmAllocation>,
        row_scales: Option<&DeviceAllocationView<'_, RocmAllocation>>,
        columns: u64,
        rows: u64,
        precision: ActivationPrecision,
    ) -> Result<bool, BackendError> {
        if self.linear_arithmetic != LinearArithmetic::Fast
            || row_scales.is_none()
            || outputs.len() < FAST_LINEAR_MIN_INPUTS
        {
            return Ok(false);
        }
        let codes = source(weights)?;
        let (scales, scales_offset) = scales_source(row_scales)?;
        bind_device(self.ordinal)?;
        let Some(scratch) = self.fast_linear_scratch() else {
            return Ok(false);
        };
        // SAFETY: the caller proved every input, weight, scale and output span on the bound device, with one
        // pointer and offset per token in each table; the outputs are unique exclusive borrows, the scratch is the
        // backend's own allocation of the stated size and every owner survives launch and sync.
        let value = unsafe {
            ffi::atlas_hip_fast_glu_linear_gated_add_rows_v1(
                sources[0].as_ptr(),
                offsets[0].as_ptr(),
                sources[1].as_ptr(),
                offsets[1].as_ptr(),
                codes,
                weights.offset(),
                scales,
                scales_offset,
                columns,
                rows,
                bf16(precision),
                sources[2].as_ptr(),
                offsets[2].as_ptr(),
                sources[3].as_ptr(),
                offsets[3].as_ptr(),
                outputs.as_ptr(),
                offsets[4].as_ptr(),
                outputs.len() as u32,
                scratch,
                FAST_LINEAR_SCRATCH_BYTES,
            )
        };
        if value == -1 {
            return Ok(false);
        }
        match status(Primitive::SequentialLinear, Stage::Execute, value) {
            Ok(()) => Ok(true),
            Err(error) => Err(error),
        }
    }

    /// Calls so far in the process that ran the fast shared-expert tail.
    #[must_use]
    pub fn fast_glu_engaged(&self) -> u64 {
        // SAFETY: a process-wide counter read without arguments.
        unsafe { ffi::atlas_hip_fast_glu_engaged_v1() }
    }
}

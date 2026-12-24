//! The fast int8 grouped linear and the device scratch it keeps.

use super::*;
use atlas_core::LinearArithmetic;

/// Quantised inputs, block scales and output pointers of one launch of 512
/// inputs by 4096 columns; the native kernel asserts the same figure. The fast
/// shared-expert tail uses the same scratch and needs less.
pub(super) const FAST_LINEAR_SCRATCH_BYTES: u64 = 2_375_680;

unsafe extern "C" {
    fn atlas_hip_fast_linear_engaged_v1() -> u64;
}

/// Fewest inputs the fast kernel takes; smaller calls stay exact.
pub(super) const FAST_LINEAR_MIN_INPUTS: usize = 17;

impl LinearArithmeticBackend for RocmDeviceMemory {
    fn set_linear_arithmetic(&mut self, arithmetic: LinearArithmetic) {
        self.linear_arithmetic = arithmetic;
    }

    fn linear_arithmetic(&self) -> LinearArithmetic {
        self.linear_arithmetic
    }
}

impl RocmDeviceMemory {
    /// The scratch, allocated on the first call and freed with the backend.
    /// `None` when the device cannot hold it; the caller then computes exactly.
    pub(super) fn fast_linear_scratch(&mut self) -> Option<*mut c_void> {
        if self.fast_scratch.is_none() {
            match self.allocate_device_bytes(FAST_LINEAR_SCRATCH_BYTES) {
                Ok(allocation) => self.fast_scratch = Some(allocation),
                Err(error) => {
                    tracing::warn!(%error, "no fast linear scratch; computing precisely");
                    return None;
                }
            }
        }
        match &self.fast_scratch {
            Some(RocmAllocation {
                resource: Some(resource),
                ..
            }) => Some(resource.pointer),
            _ => None,
        }
    }

    /// Runs the group on the fast kernel. `false` means nothing was launched
    /// and the exact kernel has to run. The device must be bound, and the
    /// caller must have validated every span, as for the exact entry.
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors the exact entry's arguments"
    )]
    pub(super) fn try_fast_linear_group_rows(
        &mut self,
        segments: &[ffi::LinearSegmentV1],
        count: u32,
        inputs: &[*const c_void],
        input_offsets: &[u64],
        columns: u64,
        dtype: u32,
        bf16_rounding: u32,
    ) -> Result<bool, BackendError> {
        let Some(scratch) = self.fast_linear_scratch() else {
            return Ok(false);
        };
        // SAFETY: the caller proved every input, weight, scale and output span on the bound device and passes
        // `count` segments per input; the outputs are unique exclusive borrows, the scratch is the backend's own
        // allocation of the stated size and every owner survives launch and sync.
        let value = unsafe {
            ffi::atlas_hip_fast_linear_group_rows_v1(
                segments.as_ptr(),
                count,
                inputs.as_ptr(),
                input_offsets.as_ptr(),
                inputs.len() as u32,
                columns,
                dtype,
                bf16_rounding,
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

    /// Groups so far in the process that ran the fast int8 linear.
    #[must_use]
    pub fn fast_linear_engaged(&self) -> u64 {
        // SAFETY: a process-wide counter read without arguments.
        unsafe { atlas_hip_fast_linear_engaged_v1() }
    }
}

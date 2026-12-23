//! The fast int8 hyper-connection mix and the device scratch it keeps.

use super::qwen4_hyper::dtype_code;
use super::*;
use atlas_core::{LinearArithmetic, Summation};

/// Normed bundles, bottlenecks, quantised inputs and row pointers of one launch
/// of 512 bundles of 4 x 2048 at rank 256; the native kernel asserts the same
/// figure.
const FAST_MIX_SCRATCH_BYTES: u64 = 22_032_384;

/// The bundles of one mix call, as the native rows entry takes them.
pub(super) struct MixRowPointers<'a> {
    pub sources: &'a [*const c_void],
    pub source_offsets: &'a [u64],
    /// Null weights and empty outputs when the site does not inject.
    pub inject_weights: (*const c_void, u64),
    pub injects: &'a [*mut c_void],
    pub inject_offsets: &'a [u64],
    pub mixed: &'a [*mut c_void],
    pub mixed_offsets: &'a [u64],
}

impl RocmDeviceMemory {
    /// Whether a mix with these weights asks for the fast kernel. Its norm and
    /// inject rows are those of the parallel order, so only that order asks.
    pub(super) fn takes_fast_mix(&self, weights: &LowRankHyperWeights<'_, RocmAllocation>) -> bool {
        self.linear_arithmetic == LinearArithmetic::Fast
            && self.summation == Summation::Parallel
            && weights.down_scale.is_some()
    }

    /// The scratch, allocated on the first call and freed with the backend.
    /// `None` when the device cannot hold it; the caller then computes exactly.
    fn fast_mix_scratch(&mut self) -> Option<*mut c_void> {
        if self.fast_mix_scratch.is_none() {
            match self.allocate_device_bytes(FAST_MIX_SCRATCH_BYTES) {
                Ok(allocation) => self.fast_mix_scratch = Some(allocation),
                Err(error) => {
                    tracing::warn!(%error, "no fast mix scratch; computing precisely");
                    return None;
                }
            }
        }
        match &self.fast_mix_scratch {
            Some(RocmAllocation {
                resource: Some(resource),
                ..
            }) => Some(resource.pointer),
            _ => None,
        }
    }

    /// Runs the mix on the fast kernel. `false` means nothing was launched and
    /// the exact kernel has to run. The device must be bound, and the caller
    /// must have validated every bundle, as for the exact entry.
    pub(super) fn try_fast_hyper_mix_rows(
        &mut self,
        rows: &MixRowPointers<'_>,
        weights: &LowRankHyperWeights<'_, RocmAllocation>,
        g: &LowRankHyperGeometry,
    ) -> Result<bool, BackendError> {
        let norm = source(&weights.norm)?;
        let down = source(&weights.down)?;
        let up = source(&weights.up)?;
        let down_scales = super::qwen4_linear::scales_source(weights.down_scale.as_ref())?;
        let up_scales = super::qwen4_linear::scales_source(weights.up_scale.as_ref())?;
        let Some(scratch) = self.fast_mix_scratch() else {
            return Ok(false);
        };
        let (injects, inject_offsets) = if rows.injects.is_empty() {
            (std::ptr::null(), std::ptr::null())
        } else {
            (rows.injects.as_ptr(), rows.inject_offsets.as_ptr())
        };
        // SAFETY: the caller proved every bundle, weight, inject and mixed span on the bound device and passes one
        // pointer and offset per bundle; the outputs are unique exclusive borrows, the scratch is the backend's own
        // allocation of the stated size and every owner survives launch and sync.
        let value = unsafe {
            ffi::atlas_hip_fast_low_rank_hyper_mix_rows_v1(
                rows.sources.as_ptr(),
                rows.source_offsets.as_ptr(),
                norm,
                weights.norm.offset(),
                down,
                weights.down.offset(),
                up,
                weights.up.offset(),
                down_scales.0,
                down_scales.1,
                up_scales.0,
                up_scales.1,
                rows.inject_weights.0,
                rows.inject_weights.1,
                injects,
                inject_offsets,
                rows.mixed.as_ptr(),
                rows.mixed_offsets.as_ptr(),
                rows.sources.len() as u32,
                g.streams(),
                g.hidden(),
                g.rank(),
                g.epsilon(),
                dtype_code(g.weight_dtype()),
                u32::from(numerical::rounds_to_bf16(g.precision())),
                scratch,
                FAST_MIX_SCRATCH_BYTES,
            )
        };
        if value == -1 {
            return Ok(false);
        }
        status(Primitive::LowRankHyperConnection, Stage::Execute, value)?;
        Ok(true)
    }
}

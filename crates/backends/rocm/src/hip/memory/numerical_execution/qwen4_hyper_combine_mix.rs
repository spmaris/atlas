use super::qwen4_hyper::dtype_code;
use super::*;
use atlas_backend::implementer::qwen4::{validate_low_rank_combine, validate_low_rank_mix};

impl RocmDeviceMemory {
    /// `combine` then `mix` of its output in one native call; each half is validated as its
    /// own method validates it, with the mix reading the combined bundle.
    #[allow(
        clippy::too_many_arguments,
        reason = "the combine and the mix keep their own operands"
    )]
    pub(super) fn low_rank_combine_mix(
        &mut self,
        combine_inputs: [&DeviceAllocationView<'_, RocmAllocation>; 3],
        combine_geometry: &LowRankHyperGeometry,
        combined: &mut DeviceAllocationViewMut<'_, RocmAllocation>,
        weights: &LowRankHyperWeights<'_, RocmAllocation>,
        inject: Option<&mut HyperInject<'_, RocmAllocation>>,
        g: &LowRankHyperGeometry,
        mixed: &mut DeviceAllocationViewMut<'_, RocmAllocation>,
    ) -> Result<(), BackendError> {
        let [streams, block, block_inject] = combine_inputs;
        super::qwen4_linear::refuse_mixed_int8(
            weights.down_scale.is_some(),
            weights.up_scale.is_some(),
        )?;
        validate_low_rank_combine(
            self.device.id(),
            streams,
            block,
            block_inject,
            combine_geometry,
            combined,
        )?;
        validate_low_rank_mix(
            self.device.id(),
            &combined.as_view(),
            weights,
            inject.as_deref(),
            g,
            mixed,
        )?;
        let combine_pointers = (source(streams)?, source(block)?, source(block_inject)?);
        let pointers = (
            source(&weights.norm)?,
            source(&weights.down)?,
            source(&weights.up)?,
        );
        let (inject_weights, inject_weights_offset) = match inject.as_deref() {
            Some(site) => (source(&site.weights)?, site.weights.offset()),
            None => (std::ptr::null(), 0),
        };
        let (inject_output, inject_output_offset) = match inject {
            Some(site) => {
                let offset = site.output.offset();
                (destination(&mut site.output)?, offset)
            }
            None => (std::ptr::null_mut(), 0),
        };
        let scales = (
            super::qwen4_linear::scales_source(weights.down_scale.as_ref())?,
            super::qwen4_linear::scales_source(weights.up_scale.as_ref())?,
        );
        let width = g.streams().saturating_mul(g.hidden());
        let (scratch, scratch_bytes) =
            self.scratch(width.saturating_add(g.rank()).saturating_mul(4))?;
        let combined_offset = combined.offset();
        let combined_pointer = destination(combined)?;
        let mixed_offset = mixed.offset();
        let out = destination(mixed)?;
        bind_device(self.ordinal)?;
        // SAFETY: both halves are validated as their own methods validate them, proving the F32
        // bundle, block, inject coefficients, weight and inject spans on the bound device; the
        // combined bundle is the mix's input at the one pointer and offset, and it, the inject
        // output and the mixed output are unique exclusive borrows. The scratch is the backend's
        // own allocation of at least `scratch_bytes`. Null inject pointers are paired.
        let value = unsafe {
            ffi::atlas_hip_low_rank_hyper_combine_mix_v1(
                combine_pointers.0,
                streams.offset(),
                combine_pointers.1,
                block.offset(),
                combine_pointers.2,
                block_inject.offset(),
                u32::from(numerical::rounds_to_bf16(combine_geometry.precision())),
                combined_pointer,
                combined_offset,
                pointers.0,
                weights.norm.offset(),
                pointers.1,
                weights.down.offset(),
                pointers.2,
                weights.up.offset(),
                scales.0.0,
                scales.0.1,
                scales.1.0,
                scales.1.1,
                inject_weights,
                inject_weights_offset,
                inject_output,
                inject_output_offset,
                g.streams(),
                g.hidden(),
                g.rank(),
                g.epsilon(),
                dtype_code(g.weight_dtype()),
                u32::from(numerical::rounds_to_bf16(g.precision())),
                scratch,
                scratch_bytes,
                out,
                mixed_offset,
                parallel_flag(self.summation),
            )
        };
        status(Primitive::LowRankHyperConnection, Stage::Execute, value)
    }
}

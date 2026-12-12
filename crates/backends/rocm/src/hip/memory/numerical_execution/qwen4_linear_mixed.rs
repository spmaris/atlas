use super::qwen4_linear::{bf16, dtype_code};
use super::qwen4_linear_group::raw_segments;
use super::*;
use atlas_backend::{LinearGroupPart, MixedRoute};

impl RocmDeviceMemory {
    /// `atlas_hip_linear_group_mixed_v1` over two validated parts; `Ok(false)` when the native
    /// entry launched nothing.
    pub(super) fn linear_group_mixed(
        &mut self,
        input: DeviceAllocationView<'_, RocmAllocation>,
        [first, second]: [LinearGroupPart<'_, '_, RocmAllocation>; 2],
        input_features: u64,
        precision: atlas_core::ActivationPrecision,
        route: Option<MixedRoute<'_, RocmAllocation>>,
    ) -> Result<bool, BackendError> {
        use atlas_backend::implementer::numerical::check_mut;
        use atlas_backend::implementer::qwen4::validate_sequential_linear_group;
        let (dtype_a, dtype_b) = (dtype_code(first.dtype)?, dtype_code(second.dtype)?);
        let device = self.device.id();
        validate_sequential_linear_group(
            device,
            &input,
            first.segments,
            input_features,
            first.dtype,
        )?;
        validate_sequential_linear_group(
            device,
            &input,
            second.segments,
            input_features,
            second.dtype,
        )?;
        let geometry = |reason| BackendError::NumericalGeometry {
            primitive: Primitive::SequentialLinear,
            reason,
        };
        let x = source(&input)?;
        let raw_a = raw_segments(first.segments)?;
        let raw_b = raw_segments(second.segments)?;
        let mut routed = None;
        if let Some(mut route) = route {
            let (Some(router), Ok(top_k)) = (raw_a.get(route.router), u32::try_from(route.top_k))
            else {
                return Err(geometry(NumericalGeometryFailure::SegmentCount));
            };
            let Ok(candidates) = u32::try_from(router.rows) else {
                return Err(geometry(NumericalGeometryFailure::SegmentCount));
            };
            if top_k == 0
                || top_k as usize > atlas_backend::MAX_PACKED_ROUTED_EXPERTS
                || candidates < top_k
            {
                return Err(geometry(NumericalGeometryFailure::SegmentCount));
            }
            check_mut(
                device,
                &route.selection,
                u64::from(top_k) * 8,
                NumericalOperand::State,
            )?;
            let selection_offset = route.selection.offset();
            let picked = destination(&mut route.selection)?;
            routed = Some((
                router.output.cast_const(),
                router.output_offset,
                candidates,
                top_k,
                picked,
                selection_offset,
            ));
        }
        let (scores, scores_offset, candidates, top_k, picked, picked_offset) =
            routed.unwrap_or((std::ptr::null(), 0, 0, 0, std::ptr::null_mut(), 0));
        bind_device(self.ordinal)?;
        // SAFETY: the input, every segment of both parts and the logits and selection spans are
        // validated on the bound device at their exact lengths; every output and the selection
        // are distinct exclusive borrows and the raw tables and every owner live past the call.
        let value = unsafe {
            ffi::atlas_hip_linear_group_mixed_v1(
                x,
                input.offset(),
                raw_a.as_ptr(),
                raw_a.len() as u32,
                dtype_a,
                raw_b.as_ptr(),
                raw_b.len() as u32,
                dtype_b,
                input_features,
                bf16(precision),
                parallel_flag(self.summation),
                scores,
                scores_offset,
                candidates,
                top_k,
                picked,
                picked_offset,
            )
        };
        // The native entry returns -1 before launching anything when the parts have no such kernel.
        if value == -1 {
            return Ok(false);
        }
        status(Primitive::SequentialLinear, Stage::Execute, value).map(|()| true)
    }
}

use super::*;

pub(super) fn bf16(precision: atlas_core::ActivationPrecision) -> u32 {
    u32::from(numerical::rounds_to_bf16(precision))
}

/// Kernel code of an F32, BF16 or I8 (row-scaled codes) weight dtype; every other
/// dtype has no ROCm kernel and is refused before any device work.
pub(super) fn dtype_code(dtype: StoredDType) -> Result<u32, BackendError> {
    match dtype {
        StoredDType::F32 => Ok(1),
        StoredDType::Bf16 => Ok(2),
        StoredDType::I8 => Ok(3),
        _ => Err(BackendError::UnsupportedLinearDType {
            stored_dtype: dtype,
        }),
    }
}

/// Refuses a pair of matrices of which only one is I8 (signalled by its row
/// scales); the fused kernels take both as I8 or neither.
pub(super) fn refuse_mixed_int8(first: bool, second: bool) -> Result<(), BackendError> {
    if first != second {
        return Err(BackendError::UnsupportedLinearDType {
            stored_dtype: StoredDType::I8,
        });
    }
    Ok(())
}

/// Device pointer and offset of optional row scales, null when absent.
pub(super) fn scales_source(
    row_scales: Option<&DeviceAllocationView<'_, RocmAllocation>>,
) -> Result<(*const c_void, u64), BackendError> {
    match row_scales {
        Some(view) => match source(view) {
            Ok(pointer) => Ok((pointer, view.offset())),
            Err(e) => Err(e),
        },
        None => Ok((std::ptr::null(), 0)),
    }
}

pub(super) fn raw_segments(
    segments: &mut [SequentialLinearSegment<'_, RocmAllocation>],
) -> Result<Vec<ffi::LinearSegmentV1>, BackendError> {
    let mut raw = Vec::with_capacity(segments.len());
    for segment in segments.iter_mut() {
        let weights = source(&segment.weights)?;
        let (scales, scales_offset) = scales_source(segment.row_scales.as_ref())?;
        let output_offset = segment.output.offset();
        raw.push(ffi::LinearSegmentV1 {
            weights,
            weights_offset: segment.weights.offset(),
            rows: segment.output_features,
            output: destination(&mut segment.output)?,
            output_offset,
            scales,
            scales_offset,
        });
    }
    Ok(raw)
}

impl SequentialLinearExecutionBackend for RocmDeviceMemory {
    fn execute_sequential_linear(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        weights: DeviceAllocationView<'_, Self::Allocation>,
        row_scales: Option<DeviceAllocationView<'_, Self::Allocation>>,
        input_features: u64,
        output_features: u64,
        stored_weight_dtype: StoredDType,
        precision: atlas_core::ActivationPrecision,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        let dtype = match dtype_code(stored_weight_dtype) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        match atlas_backend::implementer::qwen4::validate_sequential_linear(
            self.device.id(),
            &input,
            &weights,
            row_scales.as_ref(),
            input_features,
            output_features,
            stored_weight_dtype,
            &output,
        ) {
            Ok(_) => {}
            Err(e) => return Err(e),
        }
        let x = match source(&input) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let w = match source(&weights) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let (scales, scales_offset) = match scales_source(row_scales.as_ref()) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let offset = output.offset();
        let y = match destination(&mut output) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        match bind_device(self.ordinal) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        // SAFETY: validated geometry proves the F32 input, the F32, BF16 or I8
        // weight matrix (with its F32 row scales for I8) and the F32 output span
        // on the bound device; the output is a unique exclusive borrow and every
        // owner survives launch and sync.
        let value = unsafe {
            ffi::atlas_hip_sequential_linear_v1(
                x,
                input.offset(),
                w,
                weights.offset(),
                scales,
                scales_offset,
                input_features,
                output_features,
                dtype,
                bf16(precision),
                y,
                offset,
                parallel_flag(self.summation),
            )
        };
        status(Primitive::SequentialLinear, Stage::Execute, value)
    }
}

impl RoundedElementwiseExecutionBackend for RocmDeviceMemory {
    fn execute_rounded_glu(
        &mut self,
        gate: DeviceAllocationView<'_, Self::Allocation>,
        up: DeviceAllocationView<'_, Self::Allocation>,
        features: u64,
        precision: atlas_core::ActivationPrecision,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        match atlas_backend::implementer::qwen4::validate_binary(
            self.device.id(),
            &gate,
            &up,
            features,
            &output,
        ) {
            Ok(_) => {}
            Err(e) => return Err(e),
        }
        let (a, b) = match (source(&gate), source(&up)) {
            (Ok(a), Ok(b)) => (a, b),
            (Err(e), _) | (_, Err(e)) => return Err(e),
        };
        let offset = output.offset();
        let y = match destination(&mut output) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        match bind_device(self.ordinal) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        // SAFETY: validated geometry proves three exact F32 spans on the bound
        // device; the output is a unique exclusive borrow. Owners survive launch and sync.
        let value = unsafe {
            ffi::atlas_hip_rounded_glu_v1(
                a,
                gate.offset(),
                b,
                up.offset(),
                features,
                bf16(precision),
                y,
                offset,
            )
        };
        status(Primitive::RoundedElementwise, Stage::Execute, value)
    }

    fn execute_rounded_add(
        &mut self,
        left: DeviceAllocationView<'_, Self::Allocation>,
        right: DeviceAllocationView<'_, Self::Allocation>,
        features: u64,
        precision: atlas_core::ActivationPrecision,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        match atlas_backend::implementer::qwen4::validate_binary(
            self.device.id(),
            &left,
            &right,
            features,
            &output,
        ) {
            Ok(_) => {}
            Err(e) => return Err(e),
        }
        let (a, b) = match (source(&left), source(&right)) {
            (Ok(a), Ok(b)) => (a, b),
            (Err(e), _) | (_, Err(e)) => return Err(e),
        };
        let offset = output.offset();
        let y = match destination(&mut output) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        match bind_device(self.ordinal) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        // SAFETY: validated geometry proves three exact F32 spans on the bound
        // device; the output is a unique exclusive borrow. Owners survive launch and sync.
        let value = unsafe {
            ffi::atlas_hip_rounded_add_v1(
                a,
                left.offset(),
                b,
                right.offset(),
                features,
                bf16(precision),
                y,
                offset,
            )
        };
        status(Primitive::RoundedElementwise, Stage::Execute, value)
    }

    fn execute_rounded_weighted_accumulate(
        &mut self,
        contribution: DeviceAllocationView<'_, Self::Allocation>,
        weight: f32,
        features: u64,
        precision: atlas_core::ActivationPrecision,
        mut accumulator: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        match atlas_backend::implementer::qwen4::validate_weighted_accumulate(
            self.device.id(),
            &contribution,
            weight,
            features,
            &accumulator,
        ) {
            Ok(_) => {}
            Err(e) => return Err(e),
        }
        let c = match source(&contribution) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let offset = accumulator.offset();
        let y = match destination(&mut accumulator) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        match bind_device(self.ordinal) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        // SAFETY: validated geometry proves two exact F32 spans on the bound
        // device; the accumulator is a unique exclusive borrow updated in place.
        let value = unsafe {
            ffi::atlas_hip_rounded_weighted_accumulate_v1(
                c,
                contribution.offset(),
                weight,
                features,
                bf16(precision),
                y,
                offset,
            )
        };
        status(Primitive::RoundedElementwise, Stage::Execute, value)
    }

    fn execute_rounded_gated_add(
        &mut self,
        base: DeviceAllocationView<'_, Self::Allocation>,
        gated: DeviceAllocationView<'_, Self::Allocation>,
        gate_logit: DeviceAllocationView<'_, Self::Allocation>,
        features: u64,
        precision: atlas_core::ActivationPrecision,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        match atlas_backend::implementer::qwen4::validate_gated_add(
            self.device.id(),
            &base,
            &gated,
            &gate_logit,
            features,
            &output,
        ) {
            Ok(_) => {}
            Err(e) => return Err(e),
        }
        let operands = match (source(&base), source(&gated), source(&gate_logit)) {
            (Ok(a), Ok(b), Ok(c)) => (a, b, c),
            (Err(e), ..) | (_, Err(e), _) | (_, _, Err(e)) => return Err(e),
        };
        let offset = output.offset();
        let y = match destination(&mut output) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        match bind_device(self.ordinal) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        // SAFETY: validated geometry proves the F32 spans and the one-element
        // gate logit on the bound device; the output is a unique exclusive borrow.
        let value = unsafe {
            ffi::atlas_hip_rounded_gated_add_v1(
                operands.0,
                base.offset(),
                operands.1,
                gated.offset(),
                operands.2,
                gate_logit.offset(),
                features,
                bf16(precision),
                y,
                offset,
            )
        };
        status(Primitive::RoundedElementwise, Stage::Execute, value)
    }
}

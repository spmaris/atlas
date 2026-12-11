use super::qwen4_linear::bf16;
use super::*;

fn dtype_of(dtype: StoredDType) -> u32 {
    if dtype == StoredDType::F32 { 1 } else { 2 }
}

impl SequentialLinearGroupBackend for RocmDeviceMemory {
    fn execute_sequential_linear_group(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        segments: &mut [SequentialLinearSegment<'_, Self::Allocation>],
        input_features: u64,
        stored_weight_dtype: StoredDType,
        precision: atlas_core::ActivationPrecision,
    ) -> Result<(), BackendError> {
        match atlas_backend::implementer::qwen4::validate_sequential_linear_group(
            self.device.id(),
            &input,
            segments,
            input_features,
            stored_weight_dtype,
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let x = match source(&input) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let mut raw = Vec::with_capacity(segments.len());
        for segment in segments.iter_mut() {
            let w = match source(&segment.weights) {
                Ok(v) => v,
                Err(e) => return Err(e),
            };
            let output_offset = segment.output.offset();
            let y = match destination(&mut segment.output) {
                Ok(v) => v,
                Err(e) => return Err(e),
            };
            raw.push(ffi::LinearSegmentV1 {
                weights: w,
                weights_offset: segment.weights.offset(),
                rows: segment.output_features,
                output: y,
                output_offset,
            });
        }
        match bind_device(self.ordinal) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        // SAFETY: validated geometry proves the F32 input, every weight span and every F32
        // output span on the bound device; each output is a unique exclusive borrow, `raw`
        // lives past the call and every owner survives launch and sync.
        let value = unsafe {
            ffi::atlas_hip_sequential_linear_group_v1(
                x,
                input.offset(),
                raw.as_ptr(),
                raw.len() as u32,
                input_features,
                dtype_of(stored_weight_dtype),
                bf16(precision),
                parallel_flag(self.summation),
            )
        };
        status(Primitive::SequentialLinear, Stage::Execute, value)
    }

    fn execute_sequential_linear_group_rows(
        &mut self,
        inputs: &[DeviceAllocationView<'_, Self::Allocation>],
        segments: &mut [SequentialLinearSegment<'_, Self::Allocation>],
        input_features: u64,
        stored_weight_dtype: StoredDType,
        precision: atlas_core::ActivationPrecision,
    ) -> Result<(), BackendError> {
        use atlas_backend::implementer::qwen4::{group_width, validate_sequential_linear_group};
        let count = group_width(inputs.len(), segments.len())?;
        let mut pointers = Vec::with_capacity(inputs.len());
        let mut offsets = Vec::with_capacity(inputs.len());
        for (input, group) in inputs.iter().zip(segments.chunks(count)) {
            validate_sequential_linear_group(
                self.device.id(),
                input,
                group,
                input_features,
                stored_weight_dtype,
            )?;
            pointers.push(source(input)?);
            offsets.push(input.offset());
        }
        let mut raw = Vec::with_capacity(segments.len());
        for segment in segments.iter_mut() {
            let output_offset = segment.output.offset();
            raw.push(ffi::LinearSegmentV1 {
                weights: source(&segment.weights)?,
                weights_offset: segment.weights.offset(),
                rows: segment.output_features,
                output: destination(&mut segment.output)?,
                output_offset,
            });
        }
        bind_device(self.ordinal)?;
        // SAFETY: each input's group is validated as `execute_sequential_linear_group`
        // validates one, so every input, weight and output span is on the bound device;
        // each output is a unique exclusive borrow and `raw`, `pointers` and `offsets`
        // live past the call.
        let value = unsafe {
            ffi::atlas_hip_sequential_linear_group_rows_v1(
                raw.as_ptr(),
                count as u32,
                pointers.as_ptr(),
                offsets.as_ptr(),
                inputs.len() as u32,
                input_features,
                dtype_of(stored_weight_dtype),
                bf16(precision),
                parallel_flag(self.summation),
            )
        };
        status(Primitive::SequentialLinear, Stage::Execute, value)
    }
}

impl GluLinearGatedAddBackend for RocmDeviceMemory {
    fn execute_glu_linear_gated_add(
        &mut self,
        gate: DeviceAllocationView<'_, Self::Allocation>,
        up: DeviceAllocationView<'_, Self::Allocation>,
        weights: DeviceAllocationView<'_, Self::Allocation>,
        input_features: u64,
        output_features: u64,
        stored_weight_dtype: StoredDType,
        precision: atlas_core::ActivationPrecision,
        base: DeviceAllocationView<'_, Self::Allocation>,
        logit: DeviceAllocationView<'_, Self::Allocation>,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        match atlas_backend::implementer::qwen4::validate_glu_linear_gated_add(
            self.device.id(),
            &gate,
            &up,
            &weights,
            input_features,
            output_features,
            stored_weight_dtype,
            &base,
            &logit,
            &output,
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let operands = match (
            source(&gate),
            source(&up),
            source(&weights),
            source(&base),
            source(&logit),
        ) {
            (Ok(a), Ok(b), Ok(c), Ok(d), Ok(e)) => (a, b, c, d, e),
            (Err(e), ..)
            | (_, Err(e), ..)
            | (_, _, Err(e), ..)
            | (_, _, _, Err(e), _)
            | (.., Err(e)) => return Err(e),
        };
        // Only the unfused fallback (F32 weights or unaligned rows) uses the scratch.
        let scratch_bytes = input_features
            .saturating_add(output_features)
            .saturating_mul(4);
        let (scratch, scratch_bytes) = match self.scratch(scratch_bytes) {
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
        // SAFETY: validated geometry proves the F32 gate, up, base, logit and output spans and
        // the weight matrix on the bound device; the output is a unique exclusive borrow, the
        // scratch is the backend's own allocation of at least `scratch_bytes` and every owner
        // survives launch and sync.
        let value = unsafe {
            ffi::atlas_hip_glu_linear_gated_add_v1(
                operands.0,
                gate.offset(),
                operands.1,
                up.offset(),
                operands.2,
                weights.offset(),
                input_features,
                output_features,
                dtype_of(stored_weight_dtype),
                bf16(precision),
                operands.3,
                base.offset(),
                operands.4,
                logit.offset(),
                y,
                offset,
                scratch,
                scratch_bytes,
                parallel_flag(self.summation),
            )
        };
        status(Primitive::SequentialLinear, Stage::Execute, value)
    }
}

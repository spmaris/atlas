use super::fast_linear::FAST_LINEAR_MIN_INPUTS;
use super::qwen4_linear::{bf16, dtype_code, raw_segments, scales_source};
use super::*;
use atlas_backend::{GroupRoute, LinearGroupPart, MixedRoute};

impl SequentialLinearGroupBackend for RocmDeviceMemory {
    fn execute_sequential_linear_group(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        segments: &mut [SequentialLinearSegment<'_, Self::Allocation>],
        input_features: u64,
        stored_weight_dtype: StoredDType,
        precision: atlas_core::ActivationPrecision,
    ) -> Result<(), BackendError> {
        let dtype = match dtype_code(stored_weight_dtype) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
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
        let raw = match raw_segments(segments) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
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
                dtype,
                bf16(precision),
                parallel_flag(self.summation),
            )
        };
        status(Primitive::SequentialLinear, Stage::Execute, value)
    }

    fn execute_sequential_linear_group_routed(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        segments: &mut [SequentialLinearSegment<'_, Self::Allocation>],
        input_features: u64,
        stored_weight_dtype: StoredDType,
        precision: atlas_core::ActivationPrecision,
        mut route: GroupRoute<'_, Self::Allocation>,
    ) -> Result<bool, BackendError> {
        use atlas_backend::implementer::numerical::{check_mut, check_read};
        let dtype = dtype_code(stored_weight_dtype)?;
        atlas_backend::implementer::qwen4::validate_sequential_linear_group(
            self.device.id(),
            &input,
            segments,
            input_features,
            stored_weight_dtype,
        )?;
        let geometry = |reason| BackendError::NumericalGeometry {
            primitive: Primitive::SequentialLinear,
            reason,
        };
        let (Ok(candidates), Ok(top_k)) =
            (u32::try_from(route.candidates), u32::try_from(route.top_k))
        else {
            return Err(geometry(NumericalGeometryFailure::SegmentCount));
        };
        if top_k == 0
            || top_k as usize > atlas_backend::MAX_PACKED_ROUTED_EXPERTS
            || candidates < top_k
        {
            return Err(geometry(NumericalGeometryFailure::SegmentCount));
        }
        let device = self.device.id();
        check_read(
            device,
            &route.logits,
            u64::from(candidates) * 4,
            4,
            NumericalOperand::Scores,
        )?;
        check_mut(
            device,
            &route.selection,
            u64::from(top_k) * 8,
            NumericalOperand::State,
        )?;
        let x = source(&input)?;
        let raw = raw_segments(segments)?;
        let scores = source(&route.logits)?;
        let selection_offset = route.selection.offset();
        let picked = destination(&mut route.selection)?;
        bind_device(self.ordinal)?;
        // SAFETY: the input, every segment and the logits and selection spans are validated on
        // the bound device at their exact lengths; every output and the selection are distinct
        // exclusive borrows and `raw` and every owner live past the call.
        let value = unsafe {
            ffi::atlas_hip_linear_group_routed_v1(
                x,
                input.offset(),
                raw.as_ptr(),
                raw.len() as u32,
                input_features,
                dtype,
                bf16(precision),
                parallel_flag(self.summation),
                scores,
                route.logits.offset(),
                candidates,
                top_k,
                picked,
                selection_offset,
            )
        };
        // The native entry returns -1 before launching anything when the group has no such kernel.
        if value == -1 {
            return Ok(false);
        }
        status(Primitive::SequentialLinear, Stage::Execute, value).map(|()| true)
    }

    fn execute_sequential_linear_group_mixed(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        parts: [LinearGroupPart<'_, '_, Self::Allocation>; 2],
        input_features: u64,
        precision: atlas_core::ActivationPrecision,
        route: Option<MixedRoute<'_, Self::Allocation>>,
    ) -> Result<bool, BackendError> {
        self.linear_group_mixed(input, parts, input_features, precision, route)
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
        let dtype = dtype_code(stored_weight_dtype)?;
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
        let raw = raw_segments(segments)?;
        bind_device(self.ordinal)?;
        if self.linear_arithmetic == atlas_core::LinearArithmetic::Fast
            && stored_weight_dtype == StoredDType::I8
            && inputs.len() >= FAST_LINEAR_MIN_INPUTS
            && self.try_fast_linear_group_rows(
                &raw,
                count as u32,
                &pointers,
                &offsets,
                input_features,
                dtype,
                bf16(precision),
            )?
        {
            return Ok(());
        }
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
                dtype,
                bf16(precision),
                parallel_flag(self.summation),
            )
        };
        status(Primitive::SequentialLinear, Stage::Execute, value)
    }

    fn execute_sequential_linear_rows_joined(
        &mut self,
        inputs: &[DeviceAllocationView<'_, Self::Allocation>],
        weights: DeviceAllocationView<'_, Self::Allocation>,
        row_scales: Option<DeviceAllocationView<'_, Self::Allocation>>,
        input_features: u64,
        output_features: u64,
        stored_weight_dtype: StoredDType,
        precision: atlas_core::ActivationPrecision,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        use atlas_backend::implementer::qwen4::validate_sequential_linear;
        let dtype = dtype_code(stored_weight_dtype)?;
        let bytes = output_features.saturating_mul(4);
        let mut pointers = Vec::with_capacity(inputs.len());
        let mut offsets = Vec::with_capacity(inputs.len());
        let mut at = Vec::with_capacity(inputs.len());
        for (n, input) in inputs.iter().enumerate() {
            let offset = output
                .offset()
                .saturating_add(bytes.saturating_mul(n as u64));
            let row = DeviceAllocationViewMut::new(output.allocation_mut(), offset, bytes)?;
            validate_sequential_linear(
                self.device.id(),
                input,
                &weights,
                row_scales.as_ref(),
                input_features,
                output_features,
                stored_weight_dtype,
                &row,
            )?;
            pointers.push(source(input)?);
            offsets.push(input.offset());
            at.push(offset);
        }
        let (weights_pointer, target) = (source(&weights)?, destination(&mut output)?);
        let (scales, scales_offset) = scales_source(row_scales.as_ref())?;
        let raw: Vec<ffi::LinearSegmentV1> = at
            .into_iter()
            .map(|output_offset| ffi::LinearSegmentV1 {
                weights: weights_pointer,
                weights_offset: weights.offset(),
                rows: output_features,
                output: target,
                output_offset,
                scales,
                scales_offset,
            })
            .collect();
        bind_device(self.ordinal)?;
        // SAFETY: every input and its disjoint output row is validated against the shared
        // weights on this device, the output is an exclusive borrow, and `raw`, `pointers`
        // and `offsets` live past the call; segment n is input n's only segment.
        let value = unsafe {
            ffi::atlas_hip_sequential_linear_group_rows_v1(
                raw.as_ptr(),
                1,
                pointers.as_ptr(),
                offsets.as_ptr(),
                inputs.len() as u32,
                input_features,
                dtype,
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
        row_scales: Option<DeviceAllocationView<'_, Self::Allocation>>,
        input_features: u64,
        output_features: u64,
        stored_weight_dtype: StoredDType,
        precision: atlas_core::ActivationPrecision,
        base: DeviceAllocationView<'_, Self::Allocation>,
        logit: DeviceAllocationView<'_, Self::Allocation>,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        let dtype = match dtype_code(stored_weight_dtype) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        match atlas_backend::implementer::qwen4::validate_glu_linear_gated_add(
            self.device.id(),
            &gate,
            &up,
            &weights,
            row_scales.as_ref(),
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
        let (scales, scales_offset) = match scales_source(row_scales.as_ref()) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        // Only the unfused fallback (F32 weights or unaligned rows) and the parallel
        // order use the scratch.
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
                scales,
                scales_offset,
                input_features,
                output_features,
                dtype,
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

    fn execute_glu_linear_gated_add_rows(
        &mut self,
        gates: &[DeviceAllocationView<'_, Self::Allocation>],
        ups: &[DeviceAllocationView<'_, Self::Allocation>],
        weights: DeviceAllocationView<'_, Self::Allocation>,
        row_scales: Option<DeviceAllocationView<'_, Self::Allocation>>,
        input_features: u64,
        output_features: u64,
        stored_weight_dtype: StoredDType,
        precision: atlas_core::ActivationPrecision,
        bases: &[DeviceAllocationView<'_, Self::Allocation>],
        logits: &[DeviceAllocationView<'_, Self::Allocation>],
        outputs: &mut [DeviceAllocationViewMut<'_, Self::Allocation>],
    ) -> Result<(), BackendError> {
        let dtype = dtype_code(stored_weight_dtype)?;
        let rows = gates.len();
        if rows == 0
            || ups.len() != rows
            || bases.len() != rows
            || logits.len() != rows
            || outputs.len() != rows
            || u32::try_from(rows).is_err()
        {
            return Err(BackendError::NumericalGeometry {
                primitive: NumericalPrimitive::RoundedElementwise,
                reason: NumericalGeometryFailure::SegmentCount,
            });
        }
        let mut pointers = [const { Vec::new() }; 4];
        let mut offsets = [const { Vec::new() }; 5];
        let (mut ys, mut y_offsets) = (Vec::with_capacity(rows), Vec::with_capacity(rows));
        for ((((gate, up), base), logit), output) in gates
            .iter()
            .zip(ups)
            .zip(bases)
            .zip(logits)
            .zip(outputs.iter_mut())
        {
            atlas_backend::implementer::qwen4::validate_glu_linear_gated_add(
                self.device.id(),
                gate,
                up,
                &weights,
                row_scales.as_ref(),
                input_features,
                output_features,
                stored_weight_dtype,
                base,
                logit,
                output,
            )?;
            for (i, view) in [gate, up, base, logit].into_iter().enumerate() {
                pointers[i].push(source(view)?);
                offsets[i].push(view.offset());
            }
            y_offsets.push(output.offset());
            ys.push(destination(output)?);
        }
        offsets[4] = y_offsets;
        if self.try_fast_glu_linear_gated_add_rows(
            &pointers,
            &offsets,
            &ys,
            &weights,
            row_scales.as_ref(),
            input_features,
            output_features,
            precision,
        )? {
            return Ok(());
        }
        let w = source(&weights)?;
        let (scales, scales_offset) = scales_source(row_scales.as_ref())?;
        // Covers the per-token fallback and the batch's activations.
        let scratch_bytes = (input_features.saturating_add(output_features))
            .max(input_features.saturating_mul(rows.min(16) as u64))
            .saturating_mul(4);
        let (scratch, scratch_bytes) = self.scratch(scratch_bytes)?;
        bind_device(self.ordinal)?;
        // SAFETY: each token is validated as `execute_glu_linear_gated_add` validates one, so
        // every span is on the bound device; outputs are distinct exclusive borrows, the scratch
        // is the backend's own and the pointer vectors outlive the call.
        let value = unsafe {
            ffi::atlas_hip_glu_linear_gated_add_rows_v1(
                pointers[0].as_ptr(),
                offsets[0].as_ptr(),
                pointers[1].as_ptr(),
                offsets[1].as_ptr(),
                w,
                weights.offset(),
                scales,
                scales_offset,
                input_features,
                output_features,
                dtype,
                bf16(precision),
                pointers[2].as_ptr(),
                offsets[2].as_ptr(),
                pointers[3].as_ptr(),
                offsets[3].as_ptr(),
                ys.as_ptr(),
                offsets[4].as_ptr(),
                rows as u32,
                scratch,
                scratch_bytes,
                parallel_flag(self.summation),
            )
        };
        status(Primitive::SequentialLinear, Stage::Execute, value)
    }
}

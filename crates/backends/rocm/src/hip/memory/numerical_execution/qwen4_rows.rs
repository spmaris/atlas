use super::qwen4_linear::{bf16, dtype_code, scales_source};
use super::*;
use atlas_backend::NumericalOperand;
use atlas_backend::Qwen4RowsBackend;
use atlas_backend::implementer::embedding::validate_embedding_rows_geometry;
use atlas_backend::implementer::qwen4::{rows_match, rows_per_output};

/// Device pointers and byte offsets of read-only views, in order.
fn sources(
    views: &[DeviceAllocationView<'_, RocmAllocation>],
) -> Result<(Vec<*const c_void>, Vec<u64>), BackendError> {
    let mut pointers = Vec::with_capacity(views.len());
    let mut offsets = Vec::with_capacity(views.len());
    for view in views {
        pointers.push(source(view)?);
        offsets.push(view.offset());
    }
    Ok((pointers, offsets))
}

/// Device pointers and byte offsets of exclusive views, in order.
fn destinations(
    views: &mut [DeviceAllocationViewMut<'_, RocmAllocation>],
) -> Result<(Vec<*mut c_void>, Vec<u64>), BackendError> {
    let mut pointers = Vec::with_capacity(views.len());
    let mut offsets = Vec::with_capacity(views.len());
    for view in views.iter_mut() {
        offsets.push(view.offset());
        pointers.push(destination(view)?);
    }
    Ok((pointers, offsets))
}

/// A batch count as the `u32` the native entries take.
fn count(primitive: Primitive, rows: usize) -> Result<u32, BackendError> {
    match u32::try_from(rows) {
        Ok(v) => Ok(v),
        Err(_) => Err(BackendError::NumericalGeometry {
            primitive,
            reason: NumericalGeometryFailure::SegmentCount,
        }),
    }
}

impl RocmDeviceMemory {
    /// One gated launch per 64 pairs of `rounded_add` (`glu` 0) or `rounded_glu`
    /// (`glu` 1), with `rows_per_output`'s layout of results in the outputs.
    #[allow(
        clippy::too_many_arguments,
        reason = "the operation is the explicit geometry plus its operand views"
    )]
    fn rounded_binary_rows(
        &mut self,
        glu: u32,
        lefts: &[DeviceAllocationView<'_, RocmAllocation>],
        rights: &[DeviceAllocationView<'_, RocmAllocation>],
        features: u64,
        precision: atlas_core::ActivationPrecision,
        outputs: &mut [DeviceAllocationViewMut<'_, RocmAllocation>],
    ) -> Result<(), BackendError> {
        let primitive = Primitive::RoundedElementwise;
        let per = rows_per_output(lefts.len(), rights.len(), outputs.len())?;
        let bytes = match features.checked_mul(4) {
            Some(v) => v,
            None => {
                return Err(BackendError::NumericalGeometry {
                    primitive,
                    reason: NumericalGeometryFailure::SegmentCount,
                });
            }
        };
        for (left, right) in lefts.iter().zip(rights) {
            numerical::check_read(self.device.id(), left, bytes, 4, NumericalOperand::Left)?;
            numerical::check_read(self.device.id(), right, bytes, 4, NumericalOperand::Right)?;
        }
        for output in outputs.iter() {
            numerical::check_mut(
                self.device.id(),
                output,
                bytes * per as u64,
                NumericalOperand::Output,
            )?;
        }
        let n = count(primitive, lefts.len())?;
        let (a, a_offsets) = sources(lefts)?;
        let (b, b_offsets) = sources(rights)?;
        let (outs, out_offsets) = destinations(outputs)?;
        let mut y = Vec::with_capacity(lefts.len());
        let mut y_offsets = Vec::with_capacity(lefts.len());
        for index in 0..lefts.len() {
            y.push(outs[index / per]);
            y_offsets.push(out_offsets[index / per] + (index % per) as u64 * bytes);
        }
        bind_device(self.ordinal)?;
        // SAFETY: every left and right was checked as an exact F32 span of
        // `features` and every output as `per` such spans on this device; the
        // outputs are distinct exclusive borrows whose slots do not overlap, the
        // pointer tables hold `n` entries each and every owner survives launch
        // and sync.
        let value = unsafe {
            ffi::atlas_hip_rounded_binary_rows_v1(
                glu,
                a.as_ptr(),
                a_offsets.as_ptr(),
                b.as_ptr(),
                b_offsets.as_ptr(),
                y.as_ptr(),
                y_offsets.as_ptr(),
                n,
                features,
                bf16(precision),
            )
        };
        status(primitive, Stage::Execute, value)
    }
}

impl Qwen4RowsBackend for RocmDeviceMemory {
    fn execute_embedding_to_f32_rows(
        &mut self,
        rows: DeviceAllocationView<'_, Self::Allocation>,
        hidden_size: u64,
        stored_dtype: StoredDType,
        copies: u64,
        outputs: &mut [DeviceAllocationViewMut<'_, Self::Allocation>],
    ) -> Result<(), BackendError> {
        validate_embedding_rows_geometry(
            self.device.id(),
            &rows,
            hidden_size,
            stored_dtype,
            copies,
            outputs,
        )?;
        let (Ok(copies), Ok(n)) = (u32::try_from(copies), u32::try_from(outputs.len())) else {
            return Err(BackendError::EmbeddingGeometryOverflow);
        };
        let input = source(&rows)?;
        let (outs, out_offsets) = destinations(outputs)?;
        bind_device(self.ordinal)?;
        // SAFETY: `rows` was checked as exactly `n` rows of `hidden_size`
        // elements and every output as `copies` F32 rows on this device; the
        // outputs are distinct exclusive borrows, the tables hold `n` entries
        // each and every owner survives launch and sync.
        let value = unsafe {
            ffi::atlas_hip_embedding_to_f32_rows_v1(
                input,
                rows.offset(),
                hidden_size,
                if stored_dtype == StoredDType::F32 {
                    1
                } else {
                    2
                },
                copies,
                outs.as_ptr(),
                out_offsets.as_ptr(),
                n,
            )
        };
        if value != 0 {
            return Err(hip_embedding_status(
                EmbeddingExecutionOperation::Execute,
                value,
            ));
        }
        Ok(())
    }

    fn execute_rms_normalization_rows(
        &mut self,
        inputs: &[DeviceAllocationView<'_, Self::Allocation>],
        weights: &[DeviceAllocationView<'_, Self::Allocation>],
        features: u64,
        dtype: StoredDType,
        epsilon: f32,
        precision: atlas_core::ActivationPrecision,
        outputs: &mut [DeviceAllocationViewMut<'_, Self::Allocation>],
    ) -> Result<(), BackendError> {
        rows_match(
            Primitive::RmsNormalization,
            inputs.len(),
            &[weights.len(), outputs.len()],
        )?;
        for ((input, weight), output) in inputs.iter().zip(weights).zip(outputs.iter()) {
            normalization::validate(
                self.device.id(),
                input,
                weight,
                features,
                dtype,
                epsilon,
                output,
            )?;
        }
        let n = count(Primitive::RmsNormalization, inputs.len())?;
        let (x, x_offsets) = sources(inputs)?;
        let (w, w_offsets) = sources(weights)?;
        let (y, y_offsets) = destinations(outputs)?;
        bind_device(self.ordinal)?;
        // SAFETY: every triple was validated as exact F32 input and output spans of
        // `features` with matching weights on this device; the outputs are distinct
        // exclusive borrows, the tables hold `n` entries each and every owner
        // survives launch and sync.
        let value = unsafe {
            ffi::atlas_hip_rms_rows_v1(
                x.as_ptr(),
                x_offsets.as_ptr(),
                w.as_ptr(),
                w_offsets.as_ptr(),
                y.as_ptr(),
                y_offsets.as_ptr(),
                n,
                features,
                if dtype == StoredDType::F32 { 1 } else { 2 },
                epsilon,
                bf16(precision),
            )
        };
        status(Primitive::RmsNormalization, Stage::Execute, value)
    }

    fn execute_rounded_add_rows(
        &mut self,
        lefts: &[DeviceAllocationView<'_, Self::Allocation>],
        rights: &[DeviceAllocationView<'_, Self::Allocation>],
        features: u64,
        precision: atlas_core::ActivationPrecision,
        outputs: &mut [DeviceAllocationViewMut<'_, Self::Allocation>],
    ) -> Result<(), BackendError> {
        self.rounded_binary_rows(0, lefts, rights, features, precision, outputs)
    }

    fn execute_rounded_glu_rows(
        &mut self,
        gates: &[DeviceAllocationView<'_, Self::Allocation>],
        ups: &[DeviceAllocationView<'_, Self::Allocation>],
        features: u64,
        precision: atlas_core::ActivationPrecision,
        outputs: &mut [DeviceAllocationViewMut<'_, Self::Allocation>],
    ) -> Result<(), BackendError> {
        rows_match(
            Primitive::RoundedElementwise,
            gates.len(),
            &[ups.len(), outputs.len()],
        )?;
        self.rounded_binary_rows(1, gates, ups, features, precision, outputs)
    }

    fn execute_rounded_weighted_accumulate_rows(
        &mut self,
        contributions: &[DeviceAllocationView<'_, Self::Allocation>],
        weights: &[f32],
        counts: &[usize],
        features: u64,
        precision: atlas_core::ActivationPrecision,
        accumulators: &mut [DeviceAllocationViewMut<'_, Self::Allocation>],
    ) -> Result<(), BackendError> {
        let primitive = Primitive::RoundedElementwise;
        rows_match(primitive, counts.len(), &[accumulators.len()])?;
        rows_match(
            primitive,
            contributions.len(),
            &[weights.len(), counts.iter().sum()],
        )?;
        let mut at = 0;
        let mut raw_counts = Vec::with_capacity(counts.len());
        for (n, accumulator) in counts.iter().zip(accumulators.iter()) {
            for (contribution, weight) in contributions[at..at + n].iter().zip(&weights[at..at + n])
            {
                atlas_backend::implementer::qwen4::validate_weighted_accumulate(
                    self.device.id(),
                    contribution,
                    *weight,
                    features,
                    accumulator,
                )?;
            }
            raw_counts.push(count(primitive, *n)?);
            at += n;
        }
        let n = count(primitive, accumulators.len())?;
        let (c, c_offsets) = sources(contributions)?;
        let (y, y_offsets) = destinations(accumulators)?;
        bind_device(self.ordinal)?;
        // SAFETY: every contribution was validated against its accumulator as exact
        // F32 spans of `features` on this device; the accumulators are distinct
        // exclusive borrows updated in place, the contribution tables hold
        // `sum(counts)` entries and every owner survives launch and sync.
        let value = unsafe {
            ffi::atlas_hip_rounded_weighted_accumulate_rows_v1(
                c.as_ptr(),
                c_offsets.as_ptr(),
                weights.as_ptr(),
                raw_counts.as_ptr(),
                y.as_ptr(),
                y_offsets.as_ptr(),
                n,
                features,
                bf16(precision),
            )
        };
        status(primitive, Stage::Execute, value)
    }

    fn execute_sequential_linear_pairs(
        &mut self,
        inputs: &[DeviceAllocationView<'_, Self::Allocation>],
        segments: &mut [SequentialLinearSegment<'_, Self::Allocation>],
        input_features: u64,
        stored_weight_dtype: StoredDType,
        precision: atlas_core::ActivationPrecision,
    ) -> Result<(), BackendError> {
        let dtype = dtype_code(stored_weight_dtype)?;
        rows_match(Primitive::SequentialLinear, inputs.len(), &[segments.len()])?;
        // The sequential order keeps its own kernels, one call per pair.
        if parallel_flag(self.summation) == 0 && dtype != 3 {
            for (input, segment) in inputs.iter().zip(segments.iter_mut()) {
                self.execute_sequential_linear(
                    input.reborrow(),
                    segment.weights.reborrow(),
                    segment.row_scales.as_ref().map(|scales| scales.reborrow()),
                    input_features,
                    segment.output_features,
                    stored_weight_dtype,
                    precision,
                    segment.output.reborrow(),
                )?;
            }
            return Ok(());
        }
        let mut weights = Vec::with_capacity(segments.len());
        let mut weight_offsets = Vec::with_capacity(segments.len());
        let mut scales = Vec::with_capacity(segments.len());
        let mut scales_offsets = Vec::with_capacity(segments.len());
        let mut rows = Vec::with_capacity(segments.len());
        let mut outputs = Vec::with_capacity(segments.len());
        let mut output_offsets = Vec::with_capacity(segments.len());
        for (input, segment) in inputs.iter().zip(segments.iter_mut()) {
            atlas_backend::implementer::qwen4::validate_sequential_linear(
                self.device.id(),
                input,
                &segment.weights,
                segment.row_scales.as_ref(),
                input_features,
                segment.output_features,
                stored_weight_dtype,
                &segment.output,
            )?;
            weights.push(source(&segment.weights)?);
            weight_offsets.push(segment.weights.offset());
            let (scale, scale_offset) = scales_source(segment.row_scales.as_ref())?;
            scales.push(scale);
            scales_offsets.push(scale_offset);
            rows.push(segment.output_features);
            output_offsets.push(segment.output.offset());
            outputs.push(destination(&mut segment.output)?);
        }
        let n = count(Primitive::SequentialLinear, inputs.len())?;
        let (x, x_offsets) = sources(inputs)?;
        bind_device(self.ordinal)?;
        // SAFETY: every pair was validated as an F32 input, a weight matrix of
        // `rows x input_features` (with F32 row scales for I8) and an F32 output on
        // this device; the outputs are distinct exclusive borrows, the tables hold
        // `n` entries each and every owner survives launch and sync.
        let value = unsafe {
            ffi::atlas_hip_sequential_linear_pairs_v1(
                x.as_ptr(),
                x_offsets.as_ptr(),
                weights.as_ptr(),
                weight_offsets.as_ptr(),
                scales.as_ptr(),
                scales_offsets.as_ptr(),
                rows.as_ptr(),
                outputs.as_ptr(),
                output_offsets.as_ptr(),
                n,
                input_features,
                dtype,
                bf16(precision),
            )
        };
        status(Primitive::SequentialLinear, Stage::Execute, value)
    }
}

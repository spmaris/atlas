use crate::{
    BackendError, Bf16RoundingExecutionBackend, Bf16RoundingGeometry, DeviceAllocationView,
    DeviceAllocationViewMut, EmbeddingExecutionBackend, NumericalGeometryFailure,
    NumericalPrimitive, RmsNormalizationExecutionBackend, RoundedElementwiseExecutionBackend,
    SequentialLinearExecutionBackend, SequentialLinearSegment,
    embedding::validate_embedding_rows_geometry,
};
use atlas_core::{ActivationPrecision, StoredDType, TokenId};

/// Several independent calls of one Qwen4 operation in one backend call.
/// Every output is bit-equal to the call it stands for; the defaults make
/// those calls in order.
pub trait Qwen4RowsBackend:
    EmbeddingExecutionBackend
    + RmsNormalizationExecutionBackend
    + Bf16RoundingExecutionBackend
    + RoundedElementwiseExecutionBackend
    + SequentialLinearExecutionBackend
{
    /// `execute_embedding_to_f32` of row `n` of `rows` into each of the
    /// `copies` consecutive rows of `outputs[n]`; `rows` holds one table row
    /// of `hidden_size` elements per output, back to back.
    fn execute_embedding_to_f32_rows(
        &mut self,
        rows: DeviceAllocationView<'_, Self::Allocation>,
        hidden_size: u64,
        stored_dtype: StoredDType,
        copies: u64,
        outputs: &mut [DeviceAllocationViewMut<'_, Self::Allocation>],
    ) -> Result<(), BackendError> {
        let (row_bytes, slot_bytes) = validate_embedding_rows_geometry(
            rows.device_id(),
            &rows,
            hidden_size,
            stored_dtype,
            copies,
            outputs,
        )?;
        for (n, output) in outputs.iter_mut().enumerate() {
            for copy in 0..copies {
                let row = DeviceAllocationView::new(
                    rows.allocation(),
                    rows.offset() + n as u64 * row_bytes,
                    row_bytes,
                )?;
                let at = output.offset() + copy * slot_bytes;
                let slot = DeviceAllocationViewMut::new(output.allocation_mut(), at, slot_bytes)?;
                self.execute_embedding_to_f32(
                    row,
                    &[1, hidden_size],
                    stored_dtype,
                    TokenId::new(0),
                    slot,
                )?;
            }
        }
        Ok(())
    }

    /// `execute_rms_normalization(inputs[n], weights[n])` into `outputs[n]`,
    /// then `execute_bf16_rounding` of the output under BF16 activations.
    #[allow(
        clippy::too_many_arguments,
        reason = "the operation is the explicit geometry plus its operand views"
    )]
    fn execute_rms_normalization_rows(
        &mut self,
        inputs: &[DeviceAllocationView<'_, Self::Allocation>],
        weights: &[DeviceAllocationView<'_, Self::Allocation>],
        features: u64,
        dtype: StoredDType,
        epsilon: f32,
        precision: ActivationPrecision,
        outputs: &mut [DeviceAllocationViewMut<'_, Self::Allocation>],
    ) -> Result<(), BackendError> {
        rows_match(
            NumericalPrimitive::RmsNormalization,
            inputs.len(),
            &[weights.len(), outputs.len()],
        )?;
        for ((input, weight), output) in inputs.iter().zip(weights).zip(outputs.iter_mut()) {
            self.execute_rms_normalization(
                input.reborrow(),
                weight.reborrow(),
                features,
                dtype,
                epsilon,
                output.reborrow(),
            )?;
            if precision == ActivationPrecision::Bf16 {
                self.execute_bf16_rounding(
                    output.reborrow(),
                    Bf16RoundingGeometry::new(features)?,
                )?;
            }
        }
        Ok(())
    }

    /// `execute_rounded_add(lefts[n], rights[n])`. Each output holds
    /// `per = lefts.len() / outputs.len()` results in turn: result `n` goes to
    /// slot `n % per` of output `n / per`.
    fn execute_rounded_add_rows(
        &mut self,
        lefts: &[DeviceAllocationView<'_, Self::Allocation>],
        rights: &[DeviceAllocationView<'_, Self::Allocation>],
        features: u64,
        precision: ActivationPrecision,
        outputs: &mut [DeviceAllocationViewMut<'_, Self::Allocation>],
    ) -> Result<(), BackendError> {
        let per = rows_per_output(lefts.len(), rights.len(), outputs.len())?;
        let bytes = features * 4;
        for (n, (left, right)) in lefts.iter().zip(rights).enumerate() {
            let output = &mut outputs[n / per];
            let at = output.offset() + (n % per) as u64 * bytes;
            let slot = DeviceAllocationViewMut::new(output.allocation_mut(), at, bytes)?;
            self.execute_rounded_add(left.reborrow(), right.reborrow(), features, precision, slot)?;
        }
        Ok(())
    }

    /// `execute_rounded_glu(gates[n], ups[n])` into `outputs[n]`.
    fn execute_rounded_glu_rows(
        &mut self,
        gates: &[DeviceAllocationView<'_, Self::Allocation>],
        ups: &[DeviceAllocationView<'_, Self::Allocation>],
        features: u64,
        precision: ActivationPrecision,
        outputs: &mut [DeviceAllocationViewMut<'_, Self::Allocation>],
    ) -> Result<(), BackendError> {
        rows_match(
            NumericalPrimitive::RoundedElementwise,
            gates.len(),
            &[ups.len(), outputs.len()],
        )?;
        for ((gate, up), output) in gates.iter().zip(ups).zip(outputs.iter_mut()) {
            self.execute_rounded_glu(
                gate.reborrow(),
                up.reborrow(),
                features,
                precision,
                output.reborrow(),
            )?;
        }
        Ok(())
    }

    /// `execute_rounded_weighted_accumulate` of contributions into
    /// accumulators: accumulator `r` takes the next `counts[r]` entries of
    /// `contributions` and `weights` in order, after those of the
    /// accumulators before it.
    fn execute_rounded_weighted_accumulate_rows(
        &mut self,
        contributions: &[DeviceAllocationView<'_, Self::Allocation>],
        weights: &[f32],
        counts: &[usize],
        features: u64,
        precision: ActivationPrecision,
        accumulators: &mut [DeviceAllocationViewMut<'_, Self::Allocation>],
    ) -> Result<(), BackendError> {
        rows_match(
            NumericalPrimitive::RoundedElementwise,
            counts.len(),
            &[accumulators.len()],
        )?;
        rows_match(
            NumericalPrimitive::RoundedElementwise,
            contributions.len(),
            &[weights.len(), counts.iter().sum()],
        )?;
        let mut at = 0;
        for (count, accumulator) in counts.iter().zip(accumulators.iter_mut()) {
            for (contribution, weight) in contributions[at..at + count]
                .iter()
                .zip(&weights[at..at + count])
            {
                self.execute_rounded_weighted_accumulate(
                    contribution.reborrow(),
                    *weight,
                    features,
                    precision,
                    accumulator.reborrow(),
                )?;
            }
            at += count;
        }
        Ok(())
    }

    /// `execute_sequential_linear(inputs[n], segments[n])` for every `n`:
    /// unlike the grouped calls, each linear has its own input and weights.
    fn execute_sequential_linear_pairs(
        &mut self,
        inputs: &[DeviceAllocationView<'_, Self::Allocation>],
        segments: &mut [SequentialLinearSegment<'_, Self::Allocation>],
        input_features: u64,
        stored_weight_dtype: StoredDType,
        precision: ActivationPrecision,
    ) -> Result<(), BackendError> {
        rows_match(
            NumericalPrimitive::SequentialLinear,
            inputs.len(),
            &[segments.len()],
        )?;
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
        Ok(())
    }
}

/// Results per output of a batch of `lefts` and `rights` pairs written into
/// `outputs` in turn; refuses counts that do not divide evenly.
pub fn rows_per_output(lefts: usize, rights: usize, outputs: usize) -> Result<usize, BackendError> {
    if outputs == 0 || lefts == 0 || lefts != rights || !lefts.is_multiple_of(outputs) {
        return Err(BackendError::NumericalGeometry {
            primitive: NumericalPrimitive::RoundedElementwise,
            reason: NumericalGeometryFailure::SegmentCount,
        });
    }
    Ok(lefts / outputs)
}

/// Refuses an empty batch and operand lists of different lengths.
pub fn rows_match(
    primitive: NumericalPrimitive,
    rows: usize,
    others: &[usize],
) -> Result<(), BackendError> {
    if rows == 0 || others.iter().any(|n| *n != rows) {
        return Err(BackendError::NumericalGeometry {
            primitive,
            reason: NumericalGeometryFailure::SegmentCount,
        });
    }
    Ok(())
}

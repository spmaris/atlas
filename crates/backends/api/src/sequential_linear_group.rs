use crate::numerical::{NumericalGeometryFailure, NumericalPrimitive, invalid};
use crate::sequential_linear::validate_sequential_linear;
use crate::{
    BackendError, DeviceAllocation, DeviceAllocationView, DeviceAllocationViewMut, DeviceId,
    SequentialLinearExecutionBackend,
};
use atlas_core::{ActivationPrecision, StoredDType};

/// Most segments one grouped linear call accepts.
pub const MAX_LINEAR_SEGMENTS: usize = 8;

/// One output tensor of a grouped linear: `output_features` rows of
/// `weights` (a row-range view, as in `execute_sequential_linear`) written to
/// `output`.
pub struct SequentialLinearSegment<'a, A: DeviceAllocation> {
    pub weights: DeviceAllocationView<'a, A>,
    pub output_features: u64,
    pub output: DeviceAllocationViewMut<'a, A>,
}

/// Several `execute_sequential_linear` products that share one input vector,
/// issued together so a backend can fold them into fewer launches. Every
/// segment's output is bit-equal to the ungrouped call on that segment: each
/// output stays one plain left-to-right F32 chain over the columns. 1 to
/// `MAX_LINEAR_SEGMENTS` segments, each with its own distinct output.
pub trait SequentialLinearGroupBackend: SequentialLinearExecutionBackend {
    fn execute_sequential_linear_group(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        segments: &mut [SequentialLinearSegment<'_, Self::Allocation>],
        input_features: u64,
        stored_weight_dtype: StoredDType,
        precision: ActivationPrecision,
    ) -> Result<(), BackendError>;

    /// The grouped call for several inputs that share the weights: `segments`
    /// holds one group per input, input-major, so its length is a multiple of
    /// `inputs.len()`. Every output is bit-equal to the single-input call on
    /// its input; the default makes those calls in input order.
    fn execute_sequential_linear_group_rows(
        &mut self,
        inputs: &[DeviceAllocationView<'_, Self::Allocation>],
        segments: &mut [SequentialLinearSegment<'_, Self::Allocation>],
        input_features: u64,
        stored_weight_dtype: StoredDType,
        precision: ActivationPrecision,
    ) -> Result<(), BackendError> {
        let count = group_width(inputs.len(), segments.len())?;
        for (input, group) in inputs.iter().zip(segments.chunks_mut(count)) {
            self.execute_sequential_linear_group(
                input.reborrow(),
                group,
                input_features,
                stored_weight_dtype,
                precision,
            )?;
        }
        Ok(())
    }
}

/// Segments per input of a grouped call over `inputs` inputs with `segments`
/// segments in all.
pub fn group_width(inputs: usize, segments: usize) -> Result<usize, BackendError> {
    match segments.checked_div(inputs) {
        Some(width) if width > 0 && width * inputs == segments => Ok(width),
        _ => Err(invalid(
            NumericalPrimitive::SequentialLinear,
            NumericalGeometryFailure::SegmentCount,
        )),
    }
}

/// Checks the segment count and every segment as `validate_sequential_linear`
/// does against the shared input and the device.
pub fn validate_sequential_linear_group<A: DeviceAllocation>(
    device: DeviceId,
    input: &DeviceAllocationView<'_, A>,
    segments: &[SequentialLinearSegment<'_, A>],
    input_features: u64,
    dtype: StoredDType,
) -> Result<(), BackendError> {
    if segments.is_empty() || segments.len() > MAX_LINEAR_SEGMENTS {
        return Err(invalid(
            NumericalPrimitive::SequentialLinear,
            NumericalGeometryFailure::SegmentCount,
        ));
    }
    for segment in segments {
        match validate_sequential_linear(
            device,
            input,
            &segment.weights,
            input_features,
            segment.output_features,
            dtype,
            &segment.output,
        ) {
            Ok(_) => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// The grouped call as one `execute_sequential_linear` per segment, in order.
pub fn execute_segments_individually<B: SequentialLinearExecutionBackend>(
    backend: &mut B,
    input: &DeviceAllocationView<'_, B::Allocation>,
    segments: &mut [SequentialLinearSegment<'_, B::Allocation>],
    input_features: u64,
    stored_weight_dtype: StoredDType,
    precision: ActivationPrecision,
) -> Result<(), BackendError> {
    for segment in segments {
        match backend.execute_sequential_linear(
            input.reborrow(),
            segment.weights.reborrow(),
            input_features,
            segment.output_features,
            stored_weight_dtype,
            precision,
            segment.output.reborrow(),
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

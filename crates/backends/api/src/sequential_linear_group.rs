use crate::numerical::{NumericalGeometryFailure, NumericalPrimitive, invalid};
use crate::sequential_linear::validate_sequential_linear;
use crate::{
    BackendError, DeviceAllocation, DeviceAllocationView, DeviceAllocationViewMut, DeviceId,
    LinearArithmeticBackend, SequentialLinearExecutionBackend,
};
use atlas_core::{ActivationPrecision, StoredDType};

/// Most segments one grouped linear call accepts.
pub const MAX_LINEAR_SEGMENTS: usize = 8;

/// One output tensor of a grouped linear: `output_features` rows of
/// `weights` (a row-range view, as in `execute_sequential_linear`) written to
/// `output`. `row_scales` is the matching row range of the scales, present
/// exactly when the group's weights are I8.
pub struct SequentialLinearSegment<'a, A: DeviceAllocation> {
    pub weights: DeviceAllocationView<'a, A>,
    pub row_scales: Option<DeviceAllocationView<'a, A>>,
    pub output_features: u64,
    pub output: DeviceAllocationViewMut<'a, A>,
}

/// The routing of one token fused into a grouped linear call: `logits` holds
/// `candidates` F32 router logits and `selection` takes `top_k` u32 expert
/// ids then `top_k` F32 weights, exactly as `execute_routed_experts_device`
/// writes them. The logits must not be an output of the group.
pub struct GroupRoute<'a, A: DeviceAllocation> {
    pub logits: DeviceAllocationView<'a, A>,
    pub candidates: usize,
    pub top_k: usize,
    pub selection: DeviceAllocationViewMut<'a, A>,
}

/// One dtype part of a mixed grouped linear: its segments and their stored weight dtype.
pub struct LinearGroupPart<'p, 'a, A: DeviceAllocation> {
    pub segments: &'p mut [SequentialLinearSegment<'a, A>],
    pub dtype: StoredDType,
}

/// The routing of a mixed grouped call: the logits are the output of segment `router` of the
/// first part (`output_features` candidates), `selection` is laid out as in `GroupRoute`.
pub struct MixedRoute<'a, A: DeviceAllocation> {
    pub router: usize,
    pub top_k: usize,
    pub selection: DeviceAllocationViewMut<'a, A>,
}

/// Several `execute_sequential_linear` products that share one input vector,
/// issued together so a backend can fold them into fewer launches. Every
/// segment's output is bit-equal to the ungrouped call on that segment: each
/// output stays one plain left-to-right F32 chain over the columns. 1 to
/// `MAX_LINEAR_SEGMENTS` segments, each with its own distinct output.
pub trait SequentialLinearGroupBackend:
    SequentialLinearExecutionBackend + LinearArithmeticBackend
{
    fn execute_sequential_linear_group(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        segments: &mut [SequentialLinearSegment<'_, Self::Allocation>],
        input_features: u64,
        stored_weight_dtype: StoredDType,
        precision: ActivationPrecision,
    ) -> Result<(), BackendError>;

    /// `execute_sequential_linear_group` that also routes `route` in the same launch, which
    /// reads `route.logits` while the group runs. `Ok(false)` means the backend does not run
    /// this group that way: nothing was launched and no operand was touched.
    fn execute_sequential_linear_group_routed(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        segments: &mut [SequentialLinearSegment<'_, Self::Allocation>],
        input_features: u64,
        stored_weight_dtype: StoredDType,
        precision: ActivationPrecision,
        route: GroupRoute<'_, Self::Allocation>,
    ) -> Result<bool, BackendError> {
        let _ = (
            input,
            segments,
            input_features,
            stored_weight_dtype,
            precision,
            route,
        );
        Ok(false)
    }

    /// Two `execute_sequential_linear_group` calls of different stored dtypes on the same input
    /// in one launch, with `route` run once `parts[0]` is done. `Ok(false)` means the backend does not run these parts that way: nothing was
    /// launched and no operand was touched.
    fn execute_sequential_linear_group_mixed(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        parts: [LinearGroupPart<'_, '_, Self::Allocation>; 2],
        input_features: u64,
        precision: ActivationPrecision,
        route: Option<MixedRoute<'_, Self::Allocation>>,
    ) -> Result<bool, BackendError> {
        let _ = (input, parts, input_features, precision, route);
        Ok(false)
    }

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

    /// `execute_sequential_linear` of `weights` over every input, with input
    /// `n`'s `output_features` values written at element `n * output_features`
    /// of `output`, so one readback takes them all. Each output is bit-equal
    /// to the single call; the default makes those calls in input order.
    #[allow(
        clippy::too_many_arguments,
        reason = "the operation is the explicit geometry plus its operand views"
    )]
    fn execute_sequential_linear_rows_joined(
        &mut self,
        inputs: &[DeviceAllocationView<'_, Self::Allocation>],
        weights: DeviceAllocationView<'_, Self::Allocation>,
        row_scales: Option<DeviceAllocationView<'_, Self::Allocation>>,
        input_features: u64,
        output_features: u64,
        stored_weight_dtype: StoredDType,
        precision: ActivationPrecision,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        let bytes = output_features.saturating_mul(4);
        for (n, input) in inputs.iter().enumerate() {
            let at = output
                .offset()
                .saturating_add(bytes.saturating_mul(n as u64));
            let row = DeviceAllocationViewMut::new(output.allocation_mut(), at, bytes)?;
            self.execute_sequential_linear(
                input.reborrow(),
                weights.reborrow(),
                row_scales.as_ref().map(|scales| scales.reborrow()),
                input_features,
                output_features,
                stored_weight_dtype,
                precision,
                row,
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
            segment.row_scales.as_ref(),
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
            segment.row_scales.as_ref().map(|scales| scales.reborrow()),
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

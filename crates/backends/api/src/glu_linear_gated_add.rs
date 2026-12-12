use crate::numerical::{NumericalOperand, check_read, f32_bytes};
use crate::sequential_linear::validate_sequential_linear;
use crate::{
    BackendError, DeviceAllocation, DeviceAllocationView, DeviceAllocationViewMut, DeviceId,
    NumericalPrimitive, RoundedElementwiseExecutionBackend, SequentialLinearExecutionBackend,
};
use atlas_core::{ActivationPrecision, StoredDType};

/// The shared expert tail as one operation. Bit-equal to this sequence of the
/// ungrouped backend calls, with `activation` and `projected` intermediates:
///
/// ```text
/// activation = execute_rounded_glu(gate, up)                      (inter features)
/// projected  = execute_sequential_linear(activation, weights)     (hidden features)
/// output     = execute_rounded_gated_add(base, projected, logit)  (hidden features)
/// ```
///
/// `gate` and `up` are `input_features` (the intermediate width) F32, `weights`
/// is `[output_features, input_features]` (I8 codes with `row_scales`, as in
/// `execute_sequential_linear`), `base` and `output` are
/// `output_features` F32 and `logit` is one F32.
pub trait GluLinearGatedAddBackend:
    SequentialLinearExecutionBackend + RoundedElementwiseExecutionBackend
{
    #[allow(
        clippy::too_many_arguments,
        reason = "the operation is the explicit geometry plus its operand views"
    )]
    fn execute_glu_linear_gated_add(
        &mut self,
        gate: DeviceAllocationView<'_, Self::Allocation>,
        up: DeviceAllocationView<'_, Self::Allocation>,
        weights: DeviceAllocationView<'_, Self::Allocation>,
        row_scales: Option<DeviceAllocationView<'_, Self::Allocation>>,
        input_features: u64,
        output_features: u64,
        stored_weight_dtype: StoredDType,
        precision: ActivationPrecision,
        base: DeviceAllocationView<'_, Self::Allocation>,
        logit: DeviceAllocationView<'_, Self::Allocation>,
        output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError>;

    /// `execute_glu_linear_gated_add` for several tokens sharing `weights`:
    /// token `n` reads `gates[n]`, `ups[n]`, `bases[n]` and `logits[n]` and
    /// writes `outputs[n]`; the default makes one call per token in order.
    #[allow(
        clippy::too_many_arguments,
        reason = "the operation is the explicit geometry plus its operand views"
    )]
    fn execute_glu_linear_gated_add_rows(
        &mut self,
        gates: &[DeviceAllocationView<'_, Self::Allocation>],
        ups: &[DeviceAllocationView<'_, Self::Allocation>],
        weights: DeviceAllocationView<'_, Self::Allocation>,
        row_scales: Option<DeviceAllocationView<'_, Self::Allocation>>,
        input_features: u64,
        output_features: u64,
        stored_weight_dtype: StoredDType,
        precision: ActivationPrecision,
        bases: &[DeviceAllocationView<'_, Self::Allocation>],
        logits: &[DeviceAllocationView<'_, Self::Allocation>],
        outputs: &mut [DeviceAllocationViewMut<'_, Self::Allocation>],
    ) -> Result<(), BackendError> {
        let rows = gates.len();
        if rows == 0
            || ups.len() != rows
            || bases.len() != rows
            || logits.len() != rows
            || outputs.len() != rows
        {
            return Err(BackendError::NumericalGeometry {
                primitive: NumericalPrimitive::RoundedElementwise,
                reason: crate::NumericalGeometryFailure::SegmentCount,
            });
        }
        for ((((gate, up), base), logit), output) in gates
            .iter()
            .zip(ups)
            .zip(bases)
            .zip(logits)
            .zip(outputs.iter_mut())
        {
            self.execute_glu_linear_gated_add(
                gate.reborrow(),
                up.reborrow(),
                weights.reborrow(),
                row_scales.as_ref().map(|scales| scales.reborrow()),
                input_features,
                output_features,
                stored_weight_dtype,
                precision,
                base.reborrow(),
                logit.reborrow(),
                output.reborrow(),
            )?;
        }
        Ok(())
    }
}

/// Checks the linear as `validate_sequential_linear` does with `gate` as its
/// input, and `up`, `base` and `logit` against their lengths and the device.
#[allow(
    clippy::too_many_arguments,
    reason = "the operation is the explicit geometry plus its operand views"
)]
pub fn validate_glu_linear_gated_add<A: DeviceAllocation>(
    device: DeviceId,
    gate: &DeviceAllocationView<'_, A>,
    up: &DeviceAllocationView<'_, A>,
    weights: &DeviceAllocationView<'_, A>,
    row_scales: Option<&DeviceAllocationView<'_, A>>,
    input_features: u64,
    output_features: u64,
    dtype: StoredDType,
    base: &DeviceAllocationView<'_, A>,
    logit: &DeviceAllocationView<'_, A>,
    output: &DeviceAllocationViewMut<'_, A>,
) -> Result<(), BackendError> {
    match validate_sequential_linear(
        device,
        gate,
        weights,
        row_scales,
        input_features,
        output_features,
        dtype,
        output,
    ) {
        Ok(_) => {}
        Err(e) => return Err(e),
    }
    let primitive = NumericalPrimitive::RoundedElementwise;
    let (inter_bytes, hidden_bytes) = match (
        f32_bytes(input_features, primitive),
        f32_bytes(output_features, primitive),
    ) {
        (Ok(a), Ok(b)) => (a, b),
        (Err(e), _) | (_, Err(e)) => return Err(e),
    };
    match check_read(device, up, inter_bytes, 4, NumericalOperand::Right) {
        Ok(()) => {}
        Err(e) => return Err(e),
    }
    match check_read(device, base, hidden_bytes, 4, NumericalOperand::Base) {
        Ok(()) => {}
        Err(e) => return Err(e),
    }
    check_read(device, logit, 4, 4, NumericalOperand::Gate)
}

use crate::numerical::{
    check_mut, check_reads, checked_eps, float_weight_bytes, invalid, span_bytes,
};
use crate::{
    BackendError, DeviceAllocation, DeviceAllocationView, DeviceAllocationViewMut,
    DeviceCopyExecutionBackend, DeviceId, DeviceMemoryBackend, NumericalGeometryFailure,
    NumericalOperand, NumericalPrimitive,
};
use atlas_core::{ActivationPrecision, StoredDType};

const PRIMITIVE: NumericalPrimitive = NumericalPrimitive::GatedDeltaNet;

/// Geometry of the Gated DeltaNet recurrence of one token.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GatedDeltaNetGeometry {
    key_heads: u64,
    value_heads: u64,
    key_dim: u64,
    value_dim: u64,
    conv_kernel: u64,
    l2_epsilon: f32,
    norm_epsilon: f32,
    precision: ActivationPrecision,
    weight_dtype: StoredDType,
}

impl GatedDeltaNetGeometry {
    #[allow(
        clippy::too_many_arguments,
        reason = "the geometry is the explicit, validated shape of one operation"
    )]
    pub fn new(
        key_heads: u64,
        value_heads: u64,
        key_dim: u64,
        value_dim: u64,
        conv_kernel: u64,
        l2_epsilon: f32,
        norm_epsilon: f32,
        precision: ActivationPrecision,
        weight_dtype: StoredDType,
    ) -> Result<Self, BackendError> {
        for eps in [l2_epsilon, norm_epsilon] {
            match checked_eps(eps, PRIMITIVE) {
                Ok(()) => {}
                Err(e) => return Err(e),
            }
        }
        match float_weight_bytes(weight_dtype) {
            Ok(_) => {}
            Err(e) => return Err(e),
        }
        if key_heads == 0 || value_heads == 0 || !value_heads.is_multiple_of(key_heads) {
            return Err(invalid(PRIMITIVE, NumericalGeometryFailure::ZeroDimension));
        }
        let geometry = Self {
            key_heads,
            value_heads,
            key_dim,
            value_dim,
            conv_kernel,
            l2_epsilon,
            norm_epsilon,
            precision,
            weight_dtype,
        };
        match geometry.state_bytes() {
            Ok(_) => {}
            Err(e) => return Err(e),
        }
        match geometry.conv_state_bytes() {
            Ok(_) => Ok(geometry),
            Err(e) => Err(e),
        }
    }

    #[must_use]
    pub const fn key_heads(&self) -> u64 {
        self.key_heads
    }
    #[must_use]
    pub const fn value_heads(&self) -> u64 {
        self.value_heads
    }
    #[must_use]
    pub const fn key_dim(&self) -> u64 {
        self.key_dim
    }
    #[must_use]
    pub const fn value_dim(&self) -> u64 {
        self.value_dim
    }
    #[must_use]
    pub const fn conv_kernel(&self) -> u64 {
        self.conv_kernel
    }
    #[must_use]
    pub const fn l2_epsilon(&self) -> f32 {
        self.l2_epsilon
    }
    #[must_use]
    pub const fn norm_epsilon(&self) -> f32 {
        self.norm_epsilon
    }
    #[must_use]
    pub const fn precision(&self) -> ActivationPrecision {
        self.precision
    }
    #[must_use]
    pub const fn weight_dtype(&self) -> StoredDType {
        self.weight_dtype
    }
    #[must_use]
    pub const fn key_width(&self) -> u64 {
        self.key_heads * self.key_dim
    }
    #[must_use]
    pub const fn value_width(&self) -> u64 {
        self.value_heads * self.value_dim
    }
    /// Channels of the causal conv: `q | k | v`.
    #[must_use]
    pub const fn conv_channels(&self) -> u64 {
        2 * self.key_width() + self.value_width()
    }
    /// Bytes of the F32 recurrent state, `[value_heads][key_dim][value_dim]`.
    pub fn state_bytes(&self) -> Result<u64, BackendError> {
        span_bytes(
            &[self.value_heads, self.key_dim, self.value_dim],
            4,
            PRIMITIVE,
        )
    }
    /// Bytes of the F32 conv tail, `[conv_channels][conv_kernel - 1]`, oldest
    /// input first. The kernel needs at least two taps.
    pub fn conv_state_bytes(&self) -> Result<u64, BackendError> {
        if self.conv_kernel < 2 {
            return Err(invalid(PRIMITIVE, NumericalGeometryFailure::ZeroDimension));
        }
        span_bytes(&[self.conv_channels(), self.conv_kernel - 1], 4, PRIMITIVE)
    }
}

/// Small per-layer parameters of the recurrence. `conv` is
/// `[conv_channels][conv_kernel]`, `a_log` and `dt_bias` `[value_heads]`,
/// `norm` `[value_dim]`.
pub struct GatedDeltaNetWeights<'a, A: DeviceAllocation> {
    pub conv: DeviceAllocationView<'a, A>,
    pub a_log: DeviceAllocationView<'a, A>,
    pub dt_bias: DeviceAllocationView<'a, A>,
    pub norm: DeviceAllocationView<'a, A>,
}

/// Activations the four input projections produced for the token.
pub struct GatedDeltaNetInputs<'a, A: DeviceAllocation> {
    /// `[conv_channels]`, `q | k | v`.
    pub qkv: DeviceAllocationView<'a, A>,
    /// `[value_width]` output gate.
    pub z: DeviceAllocationView<'a, A>,
    /// `[value_heads]` write-strength logits.
    pub beta: DeviceAllocationView<'a, A>,
    /// `[value_heads]` decay logits.
    pub alpha: DeviceAllocationView<'a, A>,
}

/// Recurrent state of one sequence and layer. The caller zero-fills both at
/// the start of every sequence and owns them until the sequence ends.
pub struct GatedDeltaNetState<'a, A: DeviceAllocation> {
    pub conv: DeviceAllocationViewMut<'a, A>,
    pub recurrent: DeviceAllocationViewMut<'a, A>,
}

/// One-token Gated DeltaNet mixer between the input projections and the output
/// projection: causal depthwise conv with SiLU, per-head L2-normalised q/k,
/// the delta-rule state update and a gated per-head RMS norm. Plain left to
/// right F32 sums, no fused multiply-add. Under `RecurrenceArithmetic::Fused` the
/// state update may instead use fused operations and another summation order, the
/// same in every method, so all of them stay bit-equal to one another.
pub trait GatedDeltaNetExecutionBackend:
    crate::RecurrenceArithmeticBackend + DeviceMemoryBackend
{
    /// Advances `state` by one token and writes `[value_width]` gated head
    /// outputs, the input of the output projection.
    fn execute_gated_delta_net(
        &mut self,
        inputs: GatedDeltaNetInputs<'_, Self::Allocation>,
        weights: GatedDeltaNetWeights<'_, Self::Allocation>,
        geometry: GatedDeltaNetGeometry,
        state: GatedDeltaNetState<'_, Self::Allocation>,
        output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError>;

    /// Advances `state` by the tokens of `inputs` in order, writing each
    /// token's head outputs to the matching `outputs` entry; bit-equal to one
    /// `execute_gated_delta_net` per token, which the default makes.
    fn execute_gated_delta_net_rows(
        &mut self,
        inputs: &[GatedDeltaNetInputs<'_, Self::Allocation>],
        weights: &GatedDeltaNetWeights<'_, Self::Allocation>,
        geometry: GatedDeltaNetGeometry,
        state: &mut GatedDeltaNetState<'_, Self::Allocation>,
        outputs: &mut [DeviceAllocationViewMut<'_, Self::Allocation>],
    ) -> Result<(), BackendError> {
        if inputs.is_empty() || inputs.len() != outputs.len() {
            return Err(invalid(PRIMITIVE, NumericalGeometryFailure::SegmentCount));
        }
        for (input, output) in inputs.iter().zip(outputs.iter_mut()) {
            self.execute_gated_delta_net(
                input.reborrow(),
                weights.reborrow(),
                geometry,
                state.reborrow(),
                output.reborrow(),
            )?;
        }
        Ok(())
    }

    /// `execute_gated_delta_net_rows` that also leaves, in `snapshots[n]` where
    /// it is `Some`, the conv tail and recurrent state as they stand after row
    /// `n`; one entry per row. The outputs and the final `state` are bit-equal
    /// to one `execute_gated_delta_net` per row. The
    /// default runs one call per row and copies the state out.
    fn execute_gated_delta_net_rows_snapshots(
        &mut self,
        inputs: &[GatedDeltaNetInputs<'_, Self::Allocation>],
        weights: &GatedDeltaNetWeights<'_, Self::Allocation>,
        geometry: GatedDeltaNetGeometry,
        state: &mut GatedDeltaNetState<'_, Self::Allocation>,
        outputs: &mut [DeviceAllocationViewMut<'_, Self::Allocation>],
        snapshots: &mut [Option<GatedDeltaNetState<'_, Self::Allocation>>],
    ) -> Result<(), BackendError>
    where
        Self: DeviceCopyExecutionBackend,
    {
        if inputs.is_empty() || inputs.len() != outputs.len() || inputs.len() != snapshots.len() {
            return Err(invalid(PRIMITIVE, NumericalGeometryFailure::SegmentCount));
        }
        for ((input, output), snapshot) in inputs.iter().zip(outputs.iter_mut()).zip(snapshots) {
            self.execute_gated_delta_net(
                input.reborrow(),
                weights.reborrow(),
                geometry,
                state.reborrow(),
                output.reborrow(),
            )?;
            if let Some(snapshot) = snapshot {
                self.execute_device_copy(state.conv.as_view(), snapshot.conv.reborrow())?;
                self.execute_device_copy(state.recurrent.as_view(), snapshot.recurrent.reborrow())?;
            }
        }
        Ok(())
    }

    /// One token of each of several independent sequences: input `n` advances
    /// `states[n]` and writes `outputs[n]`; bit-equal to one
    /// `execute_gated_delta_net` per input, which the default makes.
    fn execute_gated_delta_net_streams(
        &mut self,
        inputs: &[GatedDeltaNetInputs<'_, Self::Allocation>],
        weights: &GatedDeltaNetWeights<'_, Self::Allocation>,
        geometry: GatedDeltaNetGeometry,
        states: &mut [GatedDeltaNetState<'_, Self::Allocation>],
        outputs: &mut [DeviceAllocationViewMut<'_, Self::Allocation>],
    ) -> Result<(), BackendError> {
        if inputs.is_empty() || inputs.len() != outputs.len() || inputs.len() != states.len() {
            return Err(invalid(PRIMITIVE, NumericalGeometryFailure::SegmentCount));
        }
        for ((input, state), output) in inputs.iter().zip(states.iter_mut()).zip(outputs.iter_mut())
        {
            self.execute_gated_delta_net(
                input.reborrow(),
                weights.reborrow(),
                geometry,
                state.reborrow(),
                output.reborrow(),
            )?;
        }
        Ok(())
    }
}

impl<A: DeviceAllocation> GatedDeltaNetInputs<'_, A> {
    /// A second set of views of the same spans.
    #[must_use]
    pub const fn reborrow(&self) -> GatedDeltaNetInputs<'_, A> {
        GatedDeltaNetInputs {
            qkv: self.qkv.reborrow(),
            z: self.z.reborrow(),
            beta: self.beta.reborrow(),
            alpha: self.alpha.reborrow(),
        }
    }
}

impl<A: DeviceAllocation> GatedDeltaNetWeights<'_, A> {
    /// A second set of views of the same spans.
    #[must_use]
    pub const fn reborrow(&self) -> GatedDeltaNetWeights<'_, A> {
        GatedDeltaNetWeights {
            conv: self.conv.reborrow(),
            a_log: self.a_log.reborrow(),
            dt_bias: self.dt_bias.reborrow(),
            norm: self.norm.reborrow(),
        }
    }
}

impl<A: DeviceAllocation> GatedDeltaNetState<'_, A> {
    /// The same state, borrowed for a shorter lifetime.
    pub const fn reborrow(&mut self) -> GatedDeltaNetState<'_, A> {
        GatedDeltaNetState {
            conv: self.conv.reborrow(),
            recurrent: self.recurrent.reborrow(),
        }
    }
}

pub fn validate_gated_delta_net<A: DeviceAllocation>(
    device: DeviceId,
    inputs: &GatedDeltaNetInputs<'_, A>,
    weights: &GatedDeltaNetWeights<'_, A>,
    g: &GatedDeltaNetGeometry,
    state: &GatedDeltaNetState<'_, A>,
    output: &DeviceAllocationViewMut<'_, A>,
) -> Result<(), BackendError> {
    let element = match float_weight_bytes(g.weight_dtype) {
        Ok(v) => v,
        Err(e) => return Err(e),
    };
    let sizes = (
        span_bytes(&[g.conv_channels()], 4, PRIMITIVE),
        span_bytes(&[g.value_width()], 4, PRIMITIVE),
        span_bytes(&[g.value_heads], 4, PRIMITIVE),
        span_bytes(&[g.conv_channels(), g.conv_kernel], element, PRIMITIVE),
        span_bytes(&[g.value_heads], element, PRIMITIVE),
        span_bytes(&[g.value_dim], element, PRIMITIVE),
    );
    let (qkv, z, heads, conv, per_head, norm) = match sizes {
        (Ok(a), Ok(b), Ok(c), Ok(d), Ok(e), Ok(f)) => (a, b, c, d, e, f),
        (Err(e), ..) | (_, Err(e), ..) | (_, _, Err(e), ..) => return Err(e),
        (_, _, _, Err(e), ..) | (_, _, _, _, Err(e), _) | (_, _, _, _, _, Err(e)) => {
            return Err(e);
        }
    };
    match check_reads(
        device,
        &[
            (&inputs.qkv, qkv, 4, NumericalOperand::Input),
            (&inputs.z, z, 4, NumericalOperand::Gate),
            (&inputs.beta, heads, 4, NumericalOperand::Left),
            (&inputs.alpha, heads, 4, NumericalOperand::Right),
            (&weights.conv, conv, element, NumericalOperand::ConvWeight),
            (&weights.a_log, per_head, element, NumericalOperand::Scale),
            (&weights.dt_bias, per_head, element, NumericalOperand::Base),
            (&weights.norm, norm, element, NumericalOperand::NormWeight),
        ],
    ) {
        Ok(()) => {}
        Err(e) => return Err(e),
    }
    let conv_state = match g.conv_state_bytes() {
        Ok(v) => v,
        Err(e) => return Err(e),
    };
    let recurrent = match g.state_bytes() {
        Ok(v) => v,
        Err(e) => return Err(e),
    };
    for (view, expected) in [(&state.conv, conv_state), (&state.recurrent, recurrent)] {
        match check_mut(device, view, expected, NumericalOperand::State) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
    }
    match span_bytes(&[g.value_width()], 4, PRIMITIVE) {
        Ok(bytes) => check_mut(device, output, bytes, NumericalOperand::Output),
        Err(e) => Err(e),
    }
}

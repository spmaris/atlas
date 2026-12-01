use crate::numerical::{check_read, check_write, invalid, validate_buffer};
use crate::{
    BackendError, DeviceAllocation, DeviceAllocationView, DeviceAllocationViewMut, DeviceId,
    DeviceMemoryBackend, NumericalGeometryFailure, NumericalOperand, NumericalPrimitive,
};

fn byte_len(elements: u64, primitive: NumericalPrimitive) -> Result<u64, BackendError> {
    match elements.checked_mul(4) {
        Some(value) => Ok(value),
        None => Err(invalid(primitive, NumericalGeometryFailure::Overflow)),
    }
}

fn checked_geometry(
    streams: u64,
    hidden: u64,
    primitive: NumericalPrimitive,
) -> Result<(), BackendError> {
    if streams == 0 || hidden == 0 {
        return Err(invalid(primitive, NumericalGeometryFailure::ZeroDimension));
    }
    let overflow = || invalid(primitive, NumericalGeometryFailure::Overflow);
    let flat = match streams.checked_mul(hidden) {
        Some(value) => value,
        None => return Err(overflow()),
    };
    let rows = match streams.checked_add(2).and_then(|v| v.checked_mul(streams)) {
        Some(value) => value,
        None => return Err(overflow()),
    };
    // `hc_head_fn` has `streams` rows, so `hc_fn` (`rows >= streams` rows) is the
    // larger matrix and bounds both.
    let elements = match rows.checked_mul(flat) {
        Some(value) => value,
        None => return Err(overflow()),
    };
    match byte_len(elements, primitive) {
        Ok(_) => {}
        Err(error) => return Err(error),
    }
    match streams.checked_mul(streams) {
        Some(squared) if squared.checked_add(streams).is_some() => {}
        _ => return Err(overflow()),
    }
    Ok(())
}

fn checked_epsilon(value: f32, primitive: NumericalPrimitive) -> Result<(), BackendError> {
    if !value.is_finite() || value <= 0. {
        return Err(invalid(primitive, NumericalGeometryFailure::Epsilon));
    }
    Ok(())
}

/// F32 geometry shared by `hc_coefficients`, `hc_mix` and `hc_post`: `streams`
/// residual streams of `hidden` features, flattened stream-major as
/// `[streams * hidden]`.
///
/// * `hc_coefficients` reads `streams`, `hc_fn [(2 + streams) * streams, streams * hidden]`,
///   `hc_base [(2 + streams) * streams]` and `hc_scale [3]`; it writes the
///   coefficients `[2 * streams + streams^2]`: `pre[streams]`, `post[streams]`,
///   then the row-major Sinkhorn-normalised `comb[j][k]`.
/// * `hc_mix` reads the streams and the coefficients (`pre` at offset 0) and
///   writes the mixed row `[hidden]`.
/// * `hc_post` reads the sublayer output `[hidden]`, the old streams and the
///   coefficients (`post` at offset `streams`, `comb` at `2 * streams`); it
///   writes the new streams.
///
/// `norm_eps` (inside `rsqrt(mean(x^2) + norm_eps)`) and `hc_eps` (added to
/// `pre`, the softmax and every Sinkhorn denominator) are distinct.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HyperConnectionGeometry {
    streams: u64,
    hidden: u64,
    sinkhorn_iterations: u32,
    norm_eps: f32,
    hc_eps: f32,
}

impl HyperConnectionGeometry {
    pub fn new(
        streams: u64,
        hidden: u64,
        sinkhorn_iterations: u32,
        norm_eps: f32,
        hc_eps: f32,
    ) -> Result<Self, BackendError> {
        let primitive = NumericalPrimitive::HyperConnectionCoefficients;
        match checked_geometry(streams, hidden, primitive) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        if sinkhorn_iterations == 0 {
            return Err(invalid(primitive, NumericalGeometryFailure::Iterations));
        }
        for epsilon in [norm_eps, hc_eps] {
            match checked_epsilon(epsilon, primitive) {
                Ok(()) => {}
                Err(error) => return Err(error),
            }
        }
        Ok(Self {
            streams,
            hidden,
            sinkhorn_iterations,
            norm_eps,
            hc_eps,
        })
    }
    #[must_use]
    pub const fn streams(self) -> u64 {
        self.streams
    }
    #[must_use]
    pub const fn hidden(self) -> u64 {
        self.hidden
    }
    #[must_use]
    pub const fn sinkhorn_iterations(self) -> u32 {
        self.sinkhorn_iterations
    }
    #[must_use]
    pub const fn norm_eps(self) -> f32 {
        self.norm_eps
    }
    #[must_use]
    pub const fn hc_eps(self) -> f32 {
        self.hc_eps
    }
    #[must_use]
    pub const fn stream_features(self) -> u64 {
        self.streams * self.hidden
    }
    #[must_use]
    pub const fn mix_features(self) -> u64 {
        (self.streams + 2) * self.streams
    }
    #[must_use]
    pub const fn coefficient_features(self) -> u64 {
        2 * self.streams + self.streams * self.streams
    }
    #[must_use]
    pub const fn stream_bytes(self) -> u64 {
        self.stream_features() * 4
    }
    #[must_use]
    pub const fn weight_bytes(self) -> u64 {
        self.mix_features() * self.stream_features() * 4
    }
    #[must_use]
    pub const fn base_bytes(self) -> u64 {
        self.mix_features() * 4
    }
    #[must_use]
    pub const fn scale_bytes(self) -> u64 {
        12
    }
    #[must_use]
    pub const fn hidden_bytes(self) -> u64 {
        self.hidden * 4
    }
    #[must_use]
    pub const fn coefficient_bytes(self) -> u64 {
        self.coefficient_features() * 4
    }

    pub fn validate_coefficients<A: DeviceAllocation>(
        self,
        device: DeviceId,
        streams: &DeviceAllocationView<'_, A>,
        hc_fn: &DeviceAllocationView<'_, A>,
        base: &DeviceAllocationView<'_, A>,
        scale: &DeviceAllocationView<'_, A>,
        coefficients: &DeviceAllocationViewMut<'_, A>,
    ) -> Result<(), BackendError> {
        for (view, bytes, operand) in [
            (streams, self.stream_bytes(), NumericalOperand::Streams),
            (hc_fn, self.weight_bytes(), NumericalOperand::Weights),
            (base, self.base_bytes(), NumericalOperand::Base),
            (scale, self.scale_bytes(), NumericalOperand::Scale),
        ] {
            match check_read(device, view, bytes, 4, operand) {
                Ok(()) => {}
                Err(error) => return Err(error),
            }
        }
        validate_buffer(
            device,
            coefficients.device_id(),
            coefficients.offset(),
            coefficients.length(),
            self.coefficient_bytes(),
            4,
            NumericalOperand::Coefficients,
        )
    }

    pub fn validate_mix<A: DeviceAllocation>(
        self,
        device: DeviceId,
        streams: &DeviceAllocationView<'_, A>,
        coefficients: &DeviceAllocationView<'_, A>,
        mixed: &DeviceAllocationViewMut<'_, A>,
    ) -> Result<(), BackendError> {
        for (view, bytes, operand) in [
            (streams, self.stream_bytes(), NumericalOperand::Streams),
            (
                coefficients,
                self.coefficient_bytes(),
                NumericalOperand::Coefficients,
            ),
        ] {
            match check_read(device, view, bytes, 4, operand) {
                Ok(()) => {}
                Err(error) => return Err(error),
            }
        }
        check_write(device, mixed, self.hidden_bytes())
    }

    pub fn validate_post<A: DeviceAllocation>(
        self,
        device: DeviceId,
        sublayer: &DeviceAllocationView<'_, A>,
        residual: &DeviceAllocationView<'_, A>,
        coefficients: &DeviceAllocationView<'_, A>,
        output: &DeviceAllocationViewMut<'_, A>,
    ) -> Result<(), BackendError> {
        for (view, bytes, operand) in [
            (sublayer, self.hidden_bytes(), NumericalOperand::Sublayer),
            (residual, self.stream_bytes(), NumericalOperand::Streams),
            (
                coefficients,
                self.coefficient_bytes(),
                NumericalOperand::Coefficients,
            ),
        ] {
            match check_read(device, view, bytes, 4, operand) {
                Ok(()) => {}
                Err(error) => return Err(error),
            }
        }
        check_write(device, output, self.stream_bytes())
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StreamCollapseGeometry {
    streams: u64,
    hidden: u64,
    norm_eps: f32,
    hc_eps: f32,
}

impl StreamCollapseGeometry {
    pub fn new(
        streams: u64,
        hidden: u64,
        norm_eps: f32,
        hc_eps: f32,
    ) -> Result<Self, BackendError> {
        let primitive = NumericalPrimitive::HyperConnectionHead;
        match checked_geometry(streams, hidden, primitive) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        for epsilon in [norm_eps, hc_eps] {
            match checked_epsilon(epsilon, primitive) {
                Ok(()) => {}
                Err(error) => return Err(error),
            }
        }
        Ok(Self {
            streams,
            hidden,
            norm_eps,
            hc_eps,
        })
    }
    #[must_use]
    pub const fn streams(self) -> u64 {
        self.streams
    }
    #[must_use]
    pub const fn hidden(self) -> u64 {
        self.hidden
    }
    #[must_use]
    pub const fn norm_eps(self) -> f32 {
        self.norm_eps
    }
    #[must_use]
    pub const fn hc_eps(self) -> f32 {
        self.hc_eps
    }
    #[must_use]
    pub const fn stream_features(self) -> u64 {
        self.streams * self.hidden
    }
    #[must_use]
    pub const fn stream_bytes(self) -> u64 {
        self.stream_features() * 4
    }
    #[must_use]
    pub const fn weight_bytes(self) -> u64 {
        self.streams * self.stream_features() * 4
    }
    #[must_use]
    pub const fn base_bytes(self) -> u64 {
        self.streams * 4
    }
    #[must_use]
    pub const fn scale_bytes(self) -> u64 {
        4
    }
    #[must_use]
    pub const fn output_bytes(self) -> u64 {
        self.hidden * 4
    }

    pub fn validate<A: DeviceAllocation>(
        self,
        device: DeviceId,
        streams: &DeviceAllocationView<'_, A>,
        hc_fn: &DeviceAllocationView<'_, A>,
        base: &DeviceAllocationView<'_, A>,
        scale: &DeviceAllocationView<'_, A>,
        output: &DeviceAllocationViewMut<'_, A>,
    ) -> Result<(), BackendError> {
        for (view, bytes, operand) in [
            (streams, self.stream_bytes(), NumericalOperand::Streams),
            (hc_fn, self.weight_bytes(), NumericalOperand::Weights),
            (base, self.base_bytes(), NumericalOperand::Base),
            (scale, self.scale_bytes(), NumericalOperand::Scale),
        ] {
            match check_read(device, view, bytes, 4, operand) {
                Ok(()) => {}
                Err(error) => return Err(error),
            }
        }
        check_write(device, output, self.output_bytes())
    }
}

pub trait HyperConnectionExecutionBackend: DeviceMemoryBackend {
    fn execute_hyper_connection_coefficients(
        &mut self,
        streams: DeviceAllocationView<'_, Self::Allocation>,
        hc_fn: DeviceAllocationView<'_, Self::Allocation>,
        hc_base: DeviceAllocationView<'_, Self::Allocation>,
        hc_scale: DeviceAllocationView<'_, Self::Allocation>,
        geometry: HyperConnectionGeometry,
        coefficients: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError>;
    fn synchronize_hyper_connection_coefficients(&mut self) -> Result<(), BackendError>;

    /// `hc_mix`: `y[d] = sum_h pre[h] * x[h][d]` with `h` ascending and `pre`
    /// read from the start of the coefficients.
    fn execute_hyper_connection_mix(
        &mut self,
        streams: DeviceAllocationView<'_, Self::Allocation>,
        coefficients: DeviceAllocationView<'_, Self::Allocation>,
        geometry: HyperConnectionGeometry,
        mixed: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError>;
    fn synchronize_hyper_connection_mix(&mut self) -> Result<(), BackendError>;

    /// `hc_post`: `new[k][d] = post[k] * x[d] + sum_j comb[j][k] * old[j][d]`.
    fn execute_hyper_connection_post(
        &mut self,
        sublayer: DeviceAllocationView<'_, Self::Allocation>,
        residual: DeviceAllocationView<'_, Self::Allocation>,
        coefficients: DeviceAllocationView<'_, Self::Allocation>,
        geometry: HyperConnectionGeometry,
        output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError>;
    fn synchronize_hyper_connection_post(&mut self) -> Result<(), BackendError>;

    fn execute_hyper_connection_head(
        &mut self,
        streams: DeviceAllocationView<'_, Self::Allocation>,
        hc_head_fn: DeviceAllocationView<'_, Self::Allocation>,
        hc_head_base: DeviceAllocationView<'_, Self::Allocation>,
        hc_head_scale: DeviceAllocationView<'_, Self::Allocation>,
        geometry: StreamCollapseGeometry,
        output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError>;
    fn synchronize_hyper_connection_head(&mut self) -> Result<(), BackendError>;
}

use crate::numerical::{check_read, check_write, invalid, validate_buffer};
use crate::{
    BackendError, DeviceAllocation, DeviceAllocationView, DeviceAllocationViewMut, DeviceId,
    DeviceMemoryBackend, NumericalGeometryFailure, NumericalOperand, NumericalPrimitive,
};

pub(crate) const DOT_BLOCK: usize = 128;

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

    pub(crate) fn validate_coefficients<A: DeviceAllocation>(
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

    pub(crate) fn validate_mix<A: DeviceAllocation>(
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

    pub(crate) fn validate_post<A: DeviceAllocation>(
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

    pub(crate) fn validate<A: DeviceAllocation>(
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

/// `rsqrt` as `1 / sqrt`, matching the independent oracle exactly.
pub(crate) fn rsqrt(x: f32) -> f32 {
    1.0 / x.sqrt()
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Sequential partial sums inside each `DOT_BLOCK`-element block, then the
/// block partials added in ascending order. Plain multiply then add.
pub(crate) fn dot_blocked(a: &[f32], b: &[f32]) -> f32 {
    let mut total = 0.0_f32;
    for (chunk_a, chunk_b) in a.chunks(DOT_BLOCK).zip(b.chunks(DOT_BLOCK)) {
        let mut partial = 0.0_f32;
        for (x, y) in chunk_a.iter().zip(chunk_b.iter()) {
            partial += x * y;
        }
        total += partial;
    }
    total
}

/// `rsqrt(mean(x^2) + norm_eps)` over the flattened streams.
fn norm_factor(streams: &[f32], norm_eps: f32) -> f32 {
    let mean_square = dot_blocked(streams, streams) / streams.len() as f32;
    rsqrt(mean_square + norm_eps)
}

/// `y[d] = sum_h weights[h] * streams[h][d]`, summed in ascending `h`.
fn ordered_stream_sum(weights: &[f32], streams: &[f32], hidden: usize) -> Vec<f32> {
    let mut y = vec![0.0_f32; hidden];
    for (d, slot) in y.iter_mut().enumerate() {
        let mut sum = 0.0_f32;
        for (h, weight) in weights.iter().enumerate() {
            sum += weight * streams[h * hidden + d];
        }
        *slot = sum;
    }
    y
}

fn normalise_columns(comb: &mut [f32], streams: usize, eps: f32) {
    for k in 0..streams {
        let mut column_sum = 0.0_f32;
        for j in 0..streams {
            column_sum += comb[j * streams + k];
        }
        for j in 0..streams {
            comb[j * streams + k] /= column_sum + eps;
        }
    }
}

pub(crate) fn reference_coefficients(
    g: HyperConnectionGeometry,
    streams: &[f32],
    hc_fn: &[f32],
    base: &[f32],
    scale: &[f32],
) -> Vec<f32> {
    let count = g.streams as usize;
    let flat = g.stream_features() as usize;
    let factor = norm_factor(streams, g.norm_eps);
    let mixes: Vec<f32> = (0..g.mix_features() as usize)
        .map(|row| dot_blocked(&hc_fn[row * flat..(row + 1) * flat], streams) * factor)
        .collect();
    let eps = g.hc_eps;
    let mut coefficients = vec![0.0_f32; g.coefficient_features() as usize];
    for j in 0..count {
        coefficients[j] = sigmoid(mixes[j] * scale[0] + base[j]) + eps;
        coefficients[count + j] = 2.0 * sigmoid(mixes[j + count] * scale[1] + base[j + count]);
    }
    let comb = &mut coefficients[2 * count..];
    for j in 0..count {
        for k in 0..count {
            let index = j * count + k + 2 * count;
            comb[j * count + k] = mixes[index] * scale[2] + base[index];
        }
    }
    for j in 0..count {
        let row = &mut comb[j * count..(j + 1) * count];
        let row_max = row.iter().fold(f32::NEG_INFINITY, |acc, v| acc.max(*v));
        for value in row.iter_mut() {
            *value = (*value - row_max).exp();
        }
        let mut row_sum = 0.0_f32;
        for value in row.iter() {
            row_sum += *value;
        }
        for value in row.iter_mut() {
            *value = *value / row_sum + eps;
        }
    }
    normalise_columns(comb, count, eps);
    for _ in 1..g.sinkhorn_iterations {
        for j in 0..count {
            let row = &mut comb[j * count..(j + 1) * count];
            let mut row_sum = 0.0_f32;
            for value in row.iter() {
                row_sum += *value;
            }
            for value in row.iter_mut() {
                *value /= row_sum + eps;
            }
        }
        normalise_columns(comb, count, eps);
    }
    coefficients
}

pub(crate) fn reference_mix(
    g: HyperConnectionGeometry,
    streams: &[f32],
    coefficients: &[f32],
) -> Vec<f32> {
    let count = g.streams as usize;
    ordered_stream_sum(&coefficients[..count], streams, g.hidden as usize)
}

/// `hc_post`: `new[k][d] = post[k] * x[d] + sum_j comb[j][k] * old[j][d]`,
/// the sum over `j` ascending and formed before the `post` term is added.
pub(crate) fn reference_post(
    g: HyperConnectionGeometry,
    sublayer: &[f32],
    residual: &[f32],
    coefficients: &[f32],
) -> Vec<f32> {
    let count = g.streams as usize;
    let hidden = g.hidden as usize;
    let post = &coefficients[count..2 * count];
    let comb = &coefficients[2 * count..];
    let mut out = vec![0.0_f32; count * hidden];
    for k in 0..count {
        for d in 0..hidden {
            let mut sum = 0.0_f32;
            for j in 0..count {
                sum += comb[j * count + k] * residual[j * hidden + d];
            }
            out[k * hidden + d] = post[k] * sublayer[d] + sum;
        }
    }
    out
}

/// `hc_head`: `pre[h] = sigmoid(mix[h] * factor * scale[0] + base[h]) + hc_eps`
/// (the norm factor applies inside the sigmoid argument), then the ordered sum.
pub(crate) fn reference_head(
    g: StreamCollapseGeometry,
    streams: &[f32],
    hc_fn: &[f32],
    base: &[f32],
    scale: &[f32],
) -> Vec<f32> {
    let count = g.streams as usize;
    let flat = g.stream_features() as usize;
    let factor = norm_factor(streams, g.norm_eps);
    let pre: Vec<f32> = (0..count)
        .map(|h| {
            let mix = dot_blocked(&hc_fn[h * flat..(h + 1) * flat], streams);
            sigmoid(mix * factor * scale[0] + base[h]) + g.hc_eps
        })
        .collect();
    ordered_stream_sum(&pre, streams, g.hidden as usize)
}

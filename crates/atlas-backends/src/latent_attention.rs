//! All activations are F32. Every long dot product sums sequentially inside
//! 128-element blocks and adds the block partials in ascending order; multiply
//! and add are never fused. `expf`, `cosf` and `sinf` are the only
//! transcendentals, and their last bits may differ between the CPU and ROCm.

use crate::hyper_connection::{dot_blocked, rsqrt};
use crate::numerical::{check_read, check_write, invalid};
use crate::quantization::bf16_round;
use crate::{
    BackendError, DeviceAllocation, DeviceAllocationView, DeviceAllocationViewMut, DeviceId,
    DeviceMemoryBackend, NumericalGeometryFailure, NumericalOperand, NumericalPrimitive,
};
use atlas_core::StoredDType;

/// The largest number of rotated pairs one call supports. The inverse
/// frequencies cross the native boundary by value, so they are bounded.
pub const MAX_TAIL_ROTARY_PAIRS: usize = 256;

/// Largest position representable exactly as an `f32` angle multiplier.
const MAX_POSITION: u64 = 16_777_216;

fn f32_bytes(elements: u64, primitive: NumericalPrimitive) -> Result<u64, BackendError> {
    match elements.checked_mul(4) {
        Some(value) => Ok(value),
        None => Err(invalid(primitive, NumericalGeometryFailure::Overflow)),
    }
}

fn checked_product(a: u64, b: u64, primitive: NumericalPrimitive) -> Result<u64, BackendError> {
    match a.checked_mul(b) {
        Some(value) => Ok(value),
        None => Err(invalid(primitive, NumericalGeometryFailure::Overflow)),
    }
}

fn positive_finite(value: f64) -> bool {
    value.is_finite() && value > 0.
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UnweightedRmsGeometry {
    rows: u64,
    features: u64,
    epsilon: f32,
    bf16_rounding: bool,
}

impl UnweightedRmsGeometry {
    pub fn new(rows: u64, features: u64, epsilon: f32) -> Result<Self, BackendError> {
        let primitive = NumericalPrimitive::UnweightedRmsNormalization;
        if rows == 0 || features == 0 {
            return Err(invalid(primitive, NumericalGeometryFailure::ZeroDimension));
        }
        let elements = match checked_product(rows, features, primitive) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        match f32_bytes(elements, primitive) {
            Ok(_) => {}
            Err(error) => return Err(error),
        }
        if !epsilon.is_finite() || epsilon <= 0. {
            return Err(invalid(primitive, NumericalGeometryFailure::Epsilon));
        }
        Ok(Self {
            rows,
            features,
            epsilon,
            bf16_rounding: false,
        })
    }
    /// Rounds every intermediate to BF16 the way the reference does when the
    /// rows are BF16 tensors (`q.square().mean(-1) + eps` then `rsqrt` then the
    /// product: each torch operation rounds its own output).
    #[must_use]
    pub const fn with_bf16_rounding(mut self) -> Self {
        self.bf16_rounding = true;
        self
    }
    #[must_use]
    pub const fn bf16_rounding(self) -> bool {
        self.bf16_rounding
    }
    #[must_use]
    pub const fn rows(self) -> u64 {
        self.rows
    }
    #[must_use]
    pub const fn features(self) -> u64 {
        self.features
    }
    #[must_use]
    pub const fn epsilon(self) -> f32 {
        self.epsilon
    }
    #[must_use]
    pub const fn bytes(self) -> u64 {
        self.rows * self.features * 4
    }

    pub(crate) fn validate<A: DeviceAllocation>(
        self,
        device: DeviceId,
        input: &DeviceAllocationView<'_, A>,
        output: &DeviceAllocationViewMut<'_, A>,
    ) -> Result<(), BackendError> {
        match check_read(device, input, self.bytes(), 4, NumericalOperand::Input) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        check_write(device, output, self.bytes())
    }
}

pub trait UnweightedRmsNormalizationExecutionBackend: DeviceMemoryBackend {
    fn execute_unweighted_rms_normalization(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        geometry: UnweightedRmsGeometry,
        output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError>;
    fn synchronize_unweighted_rms_normalization(&mut self) -> Result<(), BackendError>;
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct YarnParameters {
    factor: f64,
    original_sequence_length: u64,
    beta_fast: f64,
    beta_slow: f64,
}

impl YarnParameters {
    pub fn new(
        factor: f64,
        original_sequence_length: u64,
        beta_fast: f64,
        beta_slow: f64,
    ) -> Result<Self, BackendError> {
        if !positive_finite(factor)
            || original_sequence_length == 0
            || !positive_finite(beta_fast)
            || !positive_finite(beta_slow)
        {
            return Err(invalid(
                NumericalPrimitive::TailRotary,
                NumericalGeometryFailure::RotaryYarn,
            ));
        }
        Ok(Self {
            factor,
            original_sequence_length,
            beta_fast,
            beta_slow,
        })
    }
}

/// Rotary over the trailing `rotary_dimensions` of each of `rows` rows of
/// `width`. The leading `width - rotary_dimensions` features are copied. Pair
/// `i` of the rotated range, `(x[2i], x[2i + 1])`, is multiplied by
/// `cos(theta) + i sin(theta)` with `theta = position * inverse_frequency[i]`;
/// the inverse rotation conjugates. The rotation is applied at every position,
/// including 0, so the signed-zero effects of `a * 1 - b * 0` are preserved.
#[derive(Clone, Copy, PartialEq)]
pub struct TailRotaryGeometry {
    rows: u64,
    width: u64,
    rotary_dimensions: u64,
    position: u64,
    inverse: bool,
    pairs: usize,
    frequencies: [f32; MAX_TAIL_ROTARY_PAIRS],
}

impl std::fmt::Debug for TailRotaryGeometry {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("TailRotaryGeometry")
            .field("rows", &self.rows)
            .field("width", &self.width)
            .field("rotary_dimensions", &self.rotary_dimensions)
            .field("position", &self.position)
            .field("inverse", &self.inverse)
            .field("frequencies", &self.frequencies())
            .finish()
    }
}

impl TailRotaryGeometry {
    #[allow(
        clippy::too_many_arguments,
        reason = "the rotary geometry is explicit and validated as one unit"
    )]
    pub fn new(
        rows: u64,
        width: u64,
        rotary_dimensions: u64,
        base: f64,
        yarn: Option<YarnParameters>,
        position: u64,
        inverse: bool,
    ) -> Result<Self, BackendError> {
        let primitive = NumericalPrimitive::TailRotary;
        if rows == 0 || width == 0 {
            return Err(invalid(primitive, NumericalGeometryFailure::ZeroDimension));
        }
        let elements = match checked_product(rows, width, primitive) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        match f32_bytes(elements, primitive) {
            Ok(_) => {}
            Err(error) => return Err(error),
        }
        if rotary_dimensions == 0
            || !rotary_dimensions.is_multiple_of(2)
            || rotary_dimensions > width
            || rotary_dimensions / 2 > MAX_TAIL_ROTARY_PAIRS as u64
        {
            return Err(invalid(
                primitive,
                NumericalGeometryFailure::RotaryDimensions,
            ));
        }
        if !base.is_finite() || base <= 1. {
            return Err(invalid(primitive, NumericalGeometryFailure::RotaryBase));
        }
        if position > MAX_POSITION {
            return Err(invalid(primitive, NumericalGeometryFailure::Position));
        }
        let pairs = (rotary_dimensions / 2) as usize;
        let mut frequencies = [0.; MAX_TAIL_ROTARY_PAIRS];
        fill_frequencies(
            &mut frequencies[..pairs],
            rotary_dimensions as usize,
            base,
            yarn,
        );
        Ok(Self {
            rows,
            width,
            rotary_dimensions,
            position,
            inverse,
            pairs,
            frequencies,
        })
    }
    #[must_use]
    pub const fn rows(self) -> u64 {
        self.rows
    }
    #[must_use]
    pub const fn width(self) -> u64 {
        self.width
    }
    #[must_use]
    pub const fn rotary_dimensions(self) -> u64 {
        self.rotary_dimensions
    }
    #[must_use]
    pub const fn position(self) -> u64 {
        self.position
    }
    #[must_use]
    pub const fn inverse(self) -> bool {
        self.inverse
    }
    #[must_use]
    pub fn frequencies(&self) -> &[f32] {
        &self.frequencies[..self.pairs]
    }
    #[must_use]
    pub const fn bytes(self) -> u64 {
        self.rows * self.width * 4
    }

    pub(crate) fn validate<A: DeviceAllocation>(
        self,
        device: DeviceId,
        input: &DeviceAllocationView<'_, A>,
        output: &DeviceAllocationViewMut<'_, A>,
    ) -> Result<(), BackendError> {
        match check_read(device, input, self.bytes(), 4, NumericalOperand::Input) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        check_write(device, output, self.bytes())
    }
}

pub trait TailRotaryExecutionBackend: DeviceMemoryBackend {
    fn execute_tail_rotary(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        geometry: TailRotaryGeometry,
        output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError>;
    fn synchronize_tail_rotary(&mut self) -> Result<(), BackendError>;
}

/// Sink attention for every head over `keys` rows shared as key and value.
/// `score_j = (q . k_j) * scale` with `scale = head_dimension^-0.5` rounded
/// once to `f32`; the sink logit is not scaled and joins the softmax
/// denominator only: `o = sum_j p_j k_j / (sum_j p_j + exp(sink - max))`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SinkAttentionGeometry {
    heads: u64,
    head_dimension: u64,
    keys: u64,
    sink_dtype: StoredDType,
    scale: f32,
    bf16_rounding: bool,
}

impl SinkAttentionGeometry {
    pub fn new(
        heads: u64,
        head_dimension: u64,
        keys: u64,
        sink_dtype: StoredDType,
    ) -> Result<Self, BackendError> {
        let primitive = NumericalPrimitive::SinkAttention;
        if heads == 0 || head_dimension == 0 {
            return Err(invalid(primitive, NumericalGeometryFailure::ZeroDimension));
        }
        if keys == 0 {
            return Err(invalid(primitive, NumericalGeometryFailure::KeyCount));
        }
        for (a, b) in [(heads, head_dimension), (keys, head_dimension)] {
            let elements = match checked_product(a, b, primitive) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            match f32_bytes(elements, primitive) {
                Ok(_) => {}
                Err(error) => return Err(error),
            }
        }
        if !matches!(sink_dtype, StoredDType::F32 | StoredDType::Bf16) {
            return Err(BackendError::SinkDType { dtype: sink_dtype });
        }
        Ok(Self {
            heads,
            head_dimension,
            keys,
            sink_dtype,
            scale: (head_dimension as f64).powf(-0.5) as f32,
            bf16_rounding: false,
        })
    }
    /// Rounds the probabilities fed to the value product and the output to BF16
    /// (the reference kernel casts `acc_s` and the result to BF16). The softmax
    /// denominator keeps the unrounded probabilities.
    #[must_use]
    pub const fn with_bf16_rounding(mut self) -> Self {
        self.bf16_rounding = true;
        self
    }
    #[must_use]
    pub const fn bf16_rounding(self) -> bool {
        self.bf16_rounding
    }
    #[must_use]
    pub const fn heads(self) -> u64 {
        self.heads
    }
    #[must_use]
    pub const fn head_dimension(self) -> u64 {
        self.head_dimension
    }
    #[must_use]
    pub const fn keys(self) -> u64 {
        self.keys
    }
    #[must_use]
    pub const fn sink_dtype(self) -> StoredDType {
        self.sink_dtype
    }
    #[must_use]
    pub const fn scale(self) -> f32 {
        self.scale
    }
    #[must_use]
    pub const fn query_bytes(self) -> u64 {
        self.heads * self.head_dimension * 4
    }
    #[must_use]
    pub const fn key_bytes(self) -> u64 {
        self.keys * self.head_dimension * 4
    }
    #[must_use]
    pub const fn sink_bytes(self) -> u64 {
        self.heads
            * match self.sink_dtype {
                StoredDType::Bf16 => 2,
                _ => 4,
            }
    }

    pub(crate) fn validate<A: DeviceAllocation>(
        self,
        device: DeviceId,
        query: &DeviceAllocationView<'_, A>,
        keys: &DeviceAllocationView<'_, A>,
        sinks: &DeviceAllocationView<'_, A>,
        output: &DeviceAllocationViewMut<'_, A>,
    ) -> Result<(), BackendError> {
        let sink_alignment = match self.sink_dtype {
            StoredDType::Bf16 => 2,
            _ => 4,
        };
        for (view, bytes, alignment, operand) in [
            (query, self.query_bytes(), 4, NumericalOperand::Query),
            (keys, self.key_bytes(), 4, NumericalOperand::Key),
            (
                sinks,
                self.sink_bytes(),
                sink_alignment,
                NumericalOperand::Sink,
            ),
        ] {
            match check_read(device, view, bytes, alignment, operand) {
                Ok(()) => {}
                Err(error) => return Err(error),
            }
        }
        check_write(device, output, self.query_bytes())
    }
}

pub trait SinkAttentionExecutionBackend: DeviceMemoryBackend {
    fn execute_sink_attention(
        &mut self,
        query: DeviceAllocationView<'_, Self::Allocation>,
        keys: DeviceAllocationView<'_, Self::Allocation>,
        sinks: DeviceAllocationView<'_, Self::Allocation>,
        geometry: SinkAttentionGeometry,
        output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError>;
    fn synchronize_sink_attention(&mut self) -> Result<(), BackendError>;
}

/// Inverse frequencies exactly as the model computes them, in `f32`: the plain
/// `1 / base^(2i / dims)` and, with YaRN, a linear ramp between the
/// correction-dimension bounds that interpolates low frequencies by `factor`.
fn fill_frequencies(frequencies: &mut [f32], dims: usize, base: f64, yarn: Option<YarnParameters>) {
    let base_f32 = base as f32;
    for (i, slot) in frequencies.iter_mut().enumerate() {
        *slot = 1.0 / base_f32.powf((2 * i) as f32 / dims as f32);
    }
    if let Some(yarn) = yarn {
        let correction_dim = |rotations: f64| {
            dims as f64
                * (yarn.original_sequence_length as f64 / (rotations * 2.0 * std::f64::consts::PI))
                    .ln()
                / (2.0 * base.ln())
        };
        let low = correction_dim(yarn.beta_fast).floor().max(0.0);
        let high = correction_dim(yarn.beta_slow).ceil().min((dims - 1) as f64);
        let ramp_max = if low == high { high + 0.001 } else { high };
        for (i, slot) in frequencies.iter_mut().enumerate() {
            let ramp = ((i as f32 - low as f32) / (ramp_max as f32 - low as f32)).clamp(0.0, 1.0);
            let smooth = 1.0 - ramp;
            *slot = *slot / yarn.factor as f32 * (1.0 - smooth) + *slot * smooth;
        }
    }
}

/// `y = x * rsqrt(mean(x^2) + epsilon)` per row, `x^2` summed in 128-blocks.
pub(crate) fn reference_unweighted_rms(g: UnweightedRmsGeometry, x: &[f32]) -> Vec<f32> {
    let features = g.features as usize;
    let mut out = Vec::with_capacity(x.len());
    for row in x.chunks(features) {
        if g.bf16_rounding {
            // Each torch operation rounds its output to BF16: square, mean (F32
            // accumulation in 128-blocks), `+ eps`, rsqrt, product.
            let squares: Vec<f32> = row.iter().map(|v| bf16_round(v * v)).collect();
            let ones = vec![1.0_f32; features];
            let mean = bf16_round(dot_blocked(&squares, &ones) / features as f32);
            let shifted = bf16_round(mean + g.epsilon);
            let scale = bf16_round(rsqrt(shifted));
            out.extend(row.iter().map(|value| bf16_round(value * scale)));
        } else {
            let mean = dot_blocked(row, row) / features as f32;
            let scale = rsqrt(mean + g.epsilon);
            out.extend(row.iter().map(|value| value * scale));
        }
    }
    out
}

pub(crate) fn reference_tail_rotary(g: &TailRotaryGeometry, x: &[f32]) -> Vec<f32> {
    let width = g.width as usize;
    let tail_start = width - g.rotary_dimensions as usize;
    let mut out = x.to_vec();
    for row in out.chunks_mut(width) {
        let tail = &mut row[tail_start..];
        for (pair, inverse_frequency) in g.frequencies().iter().enumerate() {
            let theta = g.position as f32 * inverse_frequency;
            let cos = theta.cos();
            let sin = if g.inverse { -theta.sin() } else { theta.sin() };
            let (a, b) = (tail[2 * pair], tail[2 * pair + 1]);
            tail[2 * pair] = a * cos - b * sin;
            tail[2 * pair + 1] = a * sin + b * cos;
        }
    }
    out
}

/// Sink attention per head: scores, a maximum with `f32::max` (a NaN score is
/// ignored by the maximum and then poisons the denominator), exponentials,
/// an ordered denominator, the ordered weighted sum of the key rows, the
/// unscaled sink term and one division. `sinks` are decoded to `f32`.
pub(crate) fn reference_sink_attention(
    g: SinkAttentionGeometry,
    query: &[f32],
    keys: &[f32],
    sinks: &[f32],
) -> Vec<f32> {
    let head_dim = g.head_dimension as usize;
    let rows: Vec<&[f32]> = keys.chunks(head_dim).collect();
    let mut out = Vec::with_capacity(query.len());
    for (head, q) in query.chunks(head_dim).enumerate() {
        let scores: Vec<f32> = rows.iter().map(|k| dot_blocked(q, k) * g.scale).collect();
        let max = scores.iter().fold(f32::NEG_INFINITY, |acc, s| acc.max(*s));
        let probabilities: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
        let mut denominator = 0.0_f32;
        for p in &probabilities {
            denominator += p;
        }
        let mut accumulator = vec![0.0_f32; head_dim];
        for (p, key) in probabilities.iter().zip(rows.iter()) {
            let p = if g.bf16_rounding { bf16_round(*p) } else { *p };
            for (slot, value) in accumulator.iter_mut().zip(key.iter()) {
                *slot += p * value;
            }
        }
        denominator += (sinks[head] - max).exp();
        out.extend(accumulator.into_iter().map(|value| {
            let result = value / denominator;
            if g.bf16_rounding {
                bf16_round(result)
            } else {
                result
            }
        }));
    }
    out
}

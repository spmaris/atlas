use crate::{BackendError, DeviceId};
use crate::{DeviceAllocation, DeviceAllocationView, DeviceAllocationViewMut};
pub fn check_read<A: DeviceAllocation>(
    device: DeviceId,
    view: &DeviceAllocationView<'_, A>,
    bytes: u64,
    alignment: u64,
    operand: NumericalOperand,
) -> Result<(), BackendError> {
    validate_buffer(
        device,
        view.device_id(),
        view.offset(),
        view.length(),
        bytes,
        alignment,
        operand,
    )
}
pub(crate) fn check_write<A: DeviceAllocation>(
    device: DeviceId,
    view: &DeviceAllocationViewMut<'_, A>,
    bytes: u64,
) -> Result<(), BackendError> {
    validate_buffer(
        device,
        view.device_id(),
        view.offset(),
        view.length(),
        bytes,
        4,
        NumericalOperand::Output,
    )
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NumericalPrimitive {
    RmsNormalization,
    Rotary,
    SingleTokenAttention,
    Residual,
    Silu,
    Multiply,
    Scale,
    PackedF4,
    BlockScaledFp8Linear,
    HyperConnectionCoefficients,
    HyperConnectionMix,
    HyperConnectionPost,
    HyperConnectionHead,
    UnweightedRmsNormalization,
    TailRotary,
    SinkAttention,
    ActivationQuantization,
    KvFakeQuantization,
    Bf16Rounding,
    PrefixAttention,
    CompressorPool,
    DeviceCopy,
    OverlappedCompressorPool,
    HadamardFp4,
    IndexerScore,
    RowGather,
    GatedProduct,
    SequentialLinear,
    LowRankHyperConnection,
    GatedDeltaNet,
    GroupedAttention,
    NgramEmbedding,
    RoundedElementwise,
    BlockScaledE2m1Linear,
    PackedRoutedExperts,
    EngramGate,
}
pub const NUMERICAL_PRIMITIVE_COUNT: usize = 36;
impl NumericalPrimitive {
    pub const fn index(self) -> usize {
        match self {
            Self::RmsNormalization => 0,
            Self::Rotary => 1,
            Self::SingleTokenAttention => 2,
            Self::Residual => 3,
            Self::Silu => 4,
            Self::Multiply => 5,
            Self::Scale => 6,
            Self::PackedF4 => 7,
            Self::BlockScaledFp8Linear => 8,
            Self::HyperConnectionCoefficients => 9,
            Self::HyperConnectionMix => 10,
            Self::HyperConnectionPost => 11,
            Self::HyperConnectionHead => 12,
            Self::UnweightedRmsNormalization => 13,
            Self::TailRotary => 14,
            Self::SinkAttention => 15,
            Self::ActivationQuantization => 16,
            Self::KvFakeQuantization => 17,
            Self::Bf16Rounding => 18,
            Self::PrefixAttention => 19,
            Self::CompressorPool => 20,
            Self::DeviceCopy => 21,
            Self::OverlappedCompressorPool => 22,
            Self::HadamardFp4 => 23,
            Self::IndexerScore => 24,
            Self::RowGather => 25,
            Self::GatedProduct => 26,
            Self::SequentialLinear => 27,
            Self::LowRankHyperConnection => 28,
            Self::GatedDeltaNet => 29,
            Self::GroupedAttention => 30,
            Self::NgramEmbedding => 31,
            Self::RoundedElementwise => 32,
            Self::BlockScaledE2m1Linear => 33,
            Self::PackedRoutedExperts => 34,
            Self::EngramGate => 35,
        }
    }
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NumericalExecutionOperation {
    Execute,
    Synchronize,
}
impl NumericalExecutionOperation {
    pub const fn index(self) -> usize {
        match self {
            Self::Execute => 0,
            Self::Synchronize => 1,
        }
    }
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NumericalGeometryFailure {
    ZeroDimension,
    Overflow,
    Epsilon,
    RotaryDimensions,
    RotaryBase,
    Position,
    Iterations,
    RotaryYarn,
    KeyCount,
    Block,
    PowerOfTwo,
    RowLimit,
    ExpertCount,
    SegmentCount,
    /// An optional operand is present without its geometry, or absent despite it.
    Operands,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NumericalOperand {
    Scales,
    Input,
    Weights,
    Query,
    Key,
    Value,
    Left,
    Right,
    Output,
    Streams,
    Coefficients,
    Sublayer,
    Base,
    Scale,
    Sink,
    ActivationScales,
    Scores,
    PositionBias,
    PreviousValues,
    PreviousScores,
    NormWeight,
    DownWeights,
    UpWeights,
    InjectWeights,
    RowScales,
    Inject,
    ConvWeight,
    State,
    Cache,
    Gate,
}

pub(crate) fn invalid(
    primitive: NumericalPrimitive,
    reason: NumericalGeometryFailure,
) -> BackendError {
    BackendError::NumericalGeometry { primitive, reason }
}
pub(crate) fn f32_bytes(features: u64, primitive: NumericalPrimitive) -> Result<u64, BackendError> {
    if features == 0 {
        return Err(invalid(primitive, NumericalGeometryFailure::ZeroDimension));
    }
    match features.checked_mul(4) {
        Some(v) => Ok(v),
        None => Err(invalid(primitive, NumericalGeometryFailure::Overflow)),
    }
}
pub(crate) fn head_features(
    heads: u64,
    width: u64,
    primitive: NumericalPrimitive,
) -> Result<u64, BackendError> {
    if heads == 0 || width == 0 {
        return Err(invalid(primitive, NumericalGeometryFailure::ZeroDimension));
    }
    let features = match heads.checked_mul(width) {
        Some(v) => v,
        None => return Err(invalid(primitive, NumericalGeometryFailure::Overflow)),
    };
    match f32_bytes(features, primitive) {
        Ok(_) => Ok(features),
        Err(e) => Err(e),
    }
}
pub(crate) fn validate_buffer(
    device: DeviceId,
    actual: DeviceId,
    offset: u64,
    length: u64,
    expected: u64,
    alignment: u64,
    operand: NumericalOperand,
) -> Result<(), BackendError> {
    if actual != device {
        return Err(BackendError::AllocationDeviceMismatch {
            expected: device,
            actual,
        });
    }
    if !offset.is_multiple_of(alignment) {
        return Err(BackendError::NumericalAlignment {
            operand,
            offset,
            alignment,
        });
    }
    if length != expected {
        return Err(BackendError::NumericalSpan {
            operand,
            expected,
            actual: length,
        });
    }
    Ok(())
}

/// Bytes per element of an F32 or BF16 weight; other stored dtypes are not
/// executable by the Qwen4 kernels.
pub(crate) fn float_weight_bytes(dtype: atlas_core::StoredDType) -> Result<u64, BackendError> {
    match dtype {
        atlas_core::StoredDType::F32 => Ok(4),
        atlas_core::StoredDType::Bf16 => Ok(2),
        _ => Err(BackendError::UnsupportedLinearDType {
            stored_dtype: dtype,
        }),
    }
}
/// Bytes per element of a weight matrix stored as I8 codes when it has row
/// scales, else `float_bytes`.
pub(crate) const fn matrix_element_bytes<A: DeviceAllocation>(
    row_scales: Option<&DeviceAllocationView<'_, A>>,
    float_bytes: u64,
) -> u64 {
    match row_scales {
        Some(_) => 1,
        None => float_bytes,
    }
}
/// Checks the F32 row scales of a `rows`-row matrix, when it has them.
pub(crate) fn check_row_scales<A: DeviceAllocation>(
    device: DeviceId,
    row_scales: Option<&DeviceAllocationView<'_, A>>,
    rows: u64,
    primitive: NumericalPrimitive,
) -> Result<(), BackendError> {
    let scales = match row_scales {
        Some(v) => v,
        None => return Ok(()),
    };
    let bytes = match span_bytes(&[rows], 4, primitive) {
        Ok(v) => v,
        Err(e) => return Err(e),
    };
    check_read(device, scales, bytes, 4, NumericalOperand::RowScales)
}
/// Element count times `element_bytes`, or an overflow geometry error.
pub(crate) fn span_bytes(
    elements: &[u64],
    element_bytes: u64,
    primitive: NumericalPrimitive,
) -> Result<u64, BackendError> {
    let mut total = element_bytes;
    for factor in elements {
        if *factor == 0 {
            return Err(invalid(primitive, NumericalGeometryFailure::ZeroDimension));
        }
        total = match total.checked_mul(*factor) {
            Some(v) => v,
            None => return Err(invalid(primitive, NumericalGeometryFailure::Overflow)),
        };
    }
    Ok(total)
}
/// Exact-length, aligned check of a mutable view under an explicit operand.
pub fn check_mut<A: DeviceAllocation>(
    device: DeviceId,
    view: &DeviceAllocationViewMut<'_, A>,
    bytes: u64,
    operand: NumericalOperand,
) -> Result<(), BackendError> {
    validate_buffer(
        device,
        view.device_id(),
        view.offset(),
        view.length(),
        bytes,
        4,
        operand,
    )
}
/// One read operand to check: view, exact byte length, alignment, role.
pub type ReadSpan<'a, 'b, A> = (&'a DeviceAllocationView<'b, A>, u64, u64, NumericalOperand);

/// Checks every read operand in order, stopping at the first failure.
pub fn check_reads<A: DeviceAllocation>(
    device: DeviceId,
    spans: &[ReadSpan<'_, '_, A>],
) -> Result<(), BackendError> {
    for (view, bytes, alignment, operand) in spans {
        match check_read(device, view, *bytes, *alignment, *operand) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// Activation precision to the rounding flag every Qwen4 kernel shares.
#[must_use]
pub const fn rounds_to_bf16(precision: atlas_core::ActivationPrecision) -> bool {
    matches!(precision, atlas_core::ActivationPrecision::Bf16)
}

/// Epsilon must be finite and positive.
pub(crate) fn checked_eps(value: f32, primitive: NumericalPrimitive) -> Result<(), BackendError> {
    if !value.is_finite() || value <= 0. {
        return Err(invalid(primitive, NumericalGeometryFailure::Epsilon));
    }
    Ok(())
}

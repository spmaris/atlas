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
}
pub const NUMERICAL_PRIMITIVE_COUNT: usize = 27;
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

use crate::{
    BackendError, DeviceAllocation, DeviceAllocationView, DeviceAllocationViewMut, DeviceId,
    DeviceMemoryBackend,
};
use atlas_core::StoredDType;

/// Bias-free, row-major single-token matrix-vector execution. All input values
/// are F32; F32/BF16/Q8Block32 weights accumulate into F32 in increasing column
/// order. A Q8Block32 weight is the F32 product of its code and its block
/// scale, which is exact, so the result equals the F32 product of the decoded
/// matrix bit for bit.
pub trait LinearExecutionBackend: DeviceMemoryBackend {
    fn execute_linear_to_f32(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        weights: DeviceAllocationView<'_, Self::Allocation>,
        input_features: u64,
        output_features: u64,
        stored_weight_dtype: StoredDType,
        output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError>;

    /// The same product for a quantized activation: `activation_scales` holds
    /// one F32 scale per `activation_block` input columns, 32 or 128. Partial
    /// sums are as wide as these groups, and each is multiplied by its scale
    /// before it is added to the row's sum.
    #[allow(
        clippy::too_many_arguments,
        reason = "the operands of one product, as in the other linear kernels"
    )]
    fn execute_linear_with_activation_scales_to_f32(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        activation_scales: DeviceAllocationView<'_, Self::Allocation>,
        weights: DeviceAllocationView<'_, Self::Allocation>,
        activation_block: u64,
        input_features: u64,
        output_features: u64,
        stored_weight_dtype: StoredDType,
        output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError>;
}

/// Widths of the activation groups the dense product takes.
const ACTIVATION_BLOCKS: [u64; 2] = [32, 128];

/// Bytes of one matrix row of `columns` elements.
pub(crate) fn stored_row_bytes(dtype: StoredDType, columns: u64) -> Result<u64, BackendError> {
    if dtype == StoredDType::Q8Block32 && !columns.is_multiple_of(atlas_core::Q8_BLOCK_COLUMNS) {
        return Err(BackendError::PartialQuantizedBlock { columns });
    }
    match dtype.storage_bits(columns) {
        Some(bits) => Ok(bits / 8),
        None => Err(BackendError::LinearGeometryOverflow),
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LinearExecutionOperation {
    Execute,
    Synchronize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LinearSpan {
    Input,
    Weights,
    RowScales,
    ActivationScales,
    Output,
}

pub struct LinearGeometry {
    input_bytes: u64,
    weight_bytes: u64,
    output_bytes: u64,
}

impl LinearGeometry {
    pub fn new(
        input_features: u64,
        output_features: u64,
        dtype: StoredDType,
    ) -> Result<Self, BackendError> {
        match dtype {
            StoredDType::F32 | StoredDType::Bf16 | StoredDType::Q8Block32 => {
                Self::with_dtype(input_features, output_features, dtype)
            }
            _ => Err(BackendError::UnsupportedLinearDType {
                stored_dtype: dtype,
            }),
        }
    }

    /// `new` that also accepts I8 codes (one byte per weight); the per-row
    /// F32 scales travel in a separate view of `output_bytes`.
    pub fn new_sequential(
        input_features: u64,
        output_features: u64,
        dtype: StoredDType,
    ) -> Result<Self, BackendError> {
        match dtype {
            StoredDType::F32 | StoredDType::Bf16 | StoredDType::I8 => {
                Self::with_dtype(input_features, output_features, dtype)
            }
            _ => Err(BackendError::UnsupportedLinearDType {
                stored_dtype: dtype,
            }),
        }
    }

    fn with_dtype(
        input_features: u64,
        output_features: u64,
        dtype: StoredDType,
    ) -> Result<Self, BackendError> {
        if input_features == 0 || output_features == 0 {
            return Err(BackendError::LinearZeroDimension {
                input_features,
                output_features,
            });
        }
        let row_bytes = match stored_row_bytes(dtype, input_features) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let input_bytes = match input_features.checked_mul(4) {
            Some(value) => value,
            None => return Err(BackendError::LinearGeometryOverflow),
        };
        let weight_bytes = match row_bytes.checked_mul(output_features) {
            Some(value) => value,
            None => return Err(BackendError::LinearGeometryOverflow),
        };
        let output_bytes = match output_features.checked_mul(4) {
            Some(value) => value,
            None => return Err(BackendError::LinearGeometryOverflow),
        };
        Ok(Self {
            input_bytes,
            weight_bytes,
            output_bytes,
        })
    }
    #[must_use]
    pub const fn input_bytes(&self) -> u64 {
        self.input_bytes
    }
    #[must_use]
    pub const fn weight_bytes(&self) -> u64 {
        self.weight_bytes
    }
    #[must_use]
    pub const fn output_bytes(&self) -> u64 {
        self.output_bytes
    }

    pub fn validate_views<A: DeviceAllocation>(
        &self,
        device: DeviceId,
        input: &DeviceAllocationView<'_, A>,
        weights: &DeviceAllocationView<'_, A>,
        dtype: StoredDType,
        output: &DeviceAllocationViewMut<'_, A>,
    ) -> Result<(), BackendError> {
        for (span, actual_device, offset, length, expected, alignment) in [
            (
                LinearSpan::Input,
                input.device_id(),
                input.offset(),
                input.length(),
                self.input_bytes,
                4,
            ),
            (
                LinearSpan::Weights,
                weights.device_id(),
                weights.offset(),
                weights.length(),
                self.weight_bytes,
                match dtype {
                    StoredDType::I8 => 1,
                    StoredDType::Bf16 | StoredDType::Q8Block32 => 2,
                    _ => 4,
                },
            ),
            (
                LinearSpan::Output,
                output.device_id(),
                output.offset(),
                output.length(),
                self.output_bytes,
                4,
            ),
        ] {
            if actual_device != device {
                return Err(BackendError::AllocationDeviceMismatch {
                    expected: device,
                    actual: actual_device,
                });
            }
            if !offset.is_multiple_of(alignment) {
                return Err(BackendError::LinearSpanMisaligned {
                    span,
                    offset,
                    alignment,
                });
            }
            if length != expected {
                return Err(BackendError::LinearByteLengthMismatch {
                    span,
                    expected,
                    actual: length,
                });
            }
        }
        Ok(())
    }
    /// Checks that `scales` holds one F32 value per `block` input columns, and
    /// that the product takes groups of that width.
    pub fn validate_activation_scales<A: DeviceAllocation>(
        &self,
        device: DeviceId,
        scales: &DeviceAllocationView<'_, A>,
        block: u64,
    ) -> Result<(), BackendError> {
        if !ACTIVATION_BLOCKS.contains(&block) {
            return Err(BackendError::UnsupportedLinearActivationBlock { block });
        }
        if scales.device_id() != device {
            return Err(BackendError::AllocationDeviceMismatch {
                expected: device,
                actual: scales.device_id(),
            });
        }
        if !scales.offset().is_multiple_of(4) {
            return Err(BackendError::LinearSpanMisaligned {
                span: LinearSpan::ActivationScales,
                offset: scales.offset(),
                alignment: 4,
            });
        }
        let expected = self.input_bytes.div_ceil(block * 4) * 4;
        if scales.length() != expected {
            return Err(BackendError::LinearByteLengthMismatch {
                span: LinearSpan::ActivationScales,
                expected,
                actual: scales.length(),
            });
        }
        Ok(())
    }

    /// Checks `row_scales` against `dtype`: required, `output_features` F32
    /// values, for I8 weights and absent otherwise.
    pub fn validate_row_scales<A: DeviceAllocation>(
        &self,
        device: DeviceId,
        row_scales: Option<&DeviceAllocationView<'_, A>>,
        dtype: StoredDType,
    ) -> Result<(), BackendError> {
        let scales = match (dtype, row_scales) {
            (StoredDType::I8, Some(scales)) => scales,
            (StoredDType::I8, None) => {
                return Err(BackendError::UnsupportedLinearDType {
                    stored_dtype: dtype,
                });
            }
            (_, Some(_)) => {
                return Err(BackendError::UnexpectedLinearRowScales {
                    stored_dtype: dtype,
                });
            }
            (_, None) => return Ok(()),
        };
        if scales.device_id() != device {
            return Err(BackendError::AllocationDeviceMismatch {
                expected: device,
                actual: scales.device_id(),
            });
        }
        if !scales.offset().is_multiple_of(4) {
            return Err(BackendError::LinearSpanMisaligned {
                span: LinearSpan::RowScales,
                offset: scales.offset(),
                alignment: 4,
            });
        }
        if scales.length() != self.output_bytes {
            return Err(BackendError::LinearByteLengthMismatch {
                span: LinearSpan::RowScales,
                expected: self.output_bytes,
                actual: scales.length(),
            });
        }
        Ok(())
    }
}

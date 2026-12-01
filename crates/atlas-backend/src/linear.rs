use crate::{
    BackendError, DeviceAllocation, DeviceAllocationView, DeviceAllocationViewMut, DeviceId,
    DeviceMemoryBackend,
};
use atlas_core::StoredDType;

/// Bias-free, row-major single-token matrix-vector execution. All input values
/// are F32; F32/BF16 weights accumulate into F32 in increasing column order.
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
    fn synchronize_linear_execution(&mut self) -> Result<(), BackendError>;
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
        if input_features == 0 || output_features == 0 {
            return Err(BackendError::LinearZeroDimension {
                input_features,
                output_features,
            });
        }
        let element_bytes = match dtype {
            StoredDType::F32 => 4,
            StoredDType::Bf16 => 2,
            _ => {
                return Err(BackendError::UnsupportedLinearDType {
                    stored_dtype: dtype,
                });
            }
        };
        let input_bytes = match input_features.checked_mul(4) {
            Some(value) => value,
            None => return Err(BackendError::LinearGeometryOverflow),
        };
        let weight_bytes = match input_features
            .checked_mul(output_features)
            .and_then(|n| n.checked_mul(element_bytes))
        {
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
                if dtype == StoredDType::Bf16 { 2 } else { 4 },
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
}

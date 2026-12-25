use crate::numerical::{
    NumericalGeometryFailure, NumericalOperand, NumericalPrimitive, check_read, check_write,
    invalid,
};
use crate::{
    BackendError, DeviceAllocation, DeviceAllocationView, DeviceAllocationViewMut, DeviceId,
    DeviceMemoryBackend,
};
use atlas_core::StoredDType;

/// Per channel `c`, all in `f32`, never fused:
///
/// 1. `t_r = score[r][c] + bias[r][c]`, or `score[r][c]` for an unbiased pool;
/// 2. `m = max_r t_r`, the `f32::max` fold from negative infinity;
/// 3. `e_r = exp(t_r - m)`;
/// 4. `total = e_0 + e_1 + ...` in row order, starting from `0.0`;
/// 5. `pooled = sum_r value[r][c] * (e_r / total)` in row order, from `0.0`.
///
/// This is the oracle's `pool_channel`; `expf` is the only transcendental and
/// its last bits may differ between the CPU and ROCm.
pub trait CompressorPoolExecutionBackend: DeviceMemoryBackend {
    fn execute_compressor_pool(
        &mut self,
        values: DeviceAllocationView<'_, Self::Allocation>,
        scores: DeviceAllocationView<'_, Self::Allocation>,
        position_bias: Option<DeviceAllocationView<'_, Self::Allocation>>,
        geometry: CompressorPoolGeometry,
        output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError>;
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CompressorPoolGeometry {
    ratio: u64,
    width: u64,
    bias_dtype: Option<StoredDType>,
    value_bytes: u64,
    bias_bytes: u64,
    output_bytes: u64,
}

impl CompressorPoolGeometry {
    pub fn new(ratio: u64, width: u64, bias_dtype: StoredDType) -> Result<Self, BackendError> {
        Self::with_bias(ratio, width, Some(bias_dtype))
    }

    /// A pool whose scores alone decide: it takes no position bias.
    pub fn unbiased(ratio: u64, width: u64) -> Result<Self, BackendError> {
        Self::with_bias(ratio, width, None)
    }

    fn with_bias(
        ratio: u64,
        width: u64,
        bias_dtype: Option<StoredDType>,
    ) -> Result<Self, BackendError> {
        let primitive = NumericalPrimitive::CompressorPool;
        if ratio == 0 || width == 0 {
            return Err(invalid(primitive, NumericalGeometryFailure::ZeroDimension));
        }
        let bias_element_bytes: u64 = match bias_dtype {
            None => 0,
            Some(StoredDType::F32) => 4,
            Some(StoredDType::Bf16) => 2,
            Some(dtype) => return Err(BackendError::CompressorBiasDType { dtype }),
        };
        let elements = match ratio.checked_mul(width) {
            Some(value) => value,
            None => return Err(invalid(primitive, NumericalGeometryFailure::Overflow)),
        };
        let value_bytes = match elements.checked_mul(4) {
            Some(value) => value,
            None => return Err(invalid(primitive, NumericalGeometryFailure::Overflow)),
        };
        let bias_bytes = match elements.checked_mul(bias_element_bytes) {
            Some(value) => value,
            None => return Err(invalid(primitive, NumericalGeometryFailure::Overflow)),
        };
        // `width * 4 <= value_bytes`, so the output size cannot overflow.
        Ok(Self {
            ratio,
            width,
            bias_dtype,
            value_bytes,
            bias_bytes,
            output_bytes: width * 4,
        })
    }

    #[must_use]
    pub const fn ratio(self) -> u64 {
        self.ratio
    }

    #[must_use]
    pub const fn width(self) -> u64 {
        self.width
    }

    #[must_use]
    pub const fn bias_dtype(self) -> Option<StoredDType> {
        self.bias_dtype
    }

    #[must_use]
    pub const fn value_bytes(self) -> u64 {
        self.value_bytes
    }

    #[must_use]
    pub const fn bias_bytes(self) -> u64 {
        self.bias_bytes
    }

    #[must_use]
    pub const fn output_bytes(self) -> u64 {
        self.output_bytes
    }

    pub fn validate<A: DeviceAllocation>(
        self,
        device: DeviceId,
        values: &DeviceAllocationView<'_, A>,
        scores: &DeviceAllocationView<'_, A>,
        position_bias: Option<&DeviceAllocationView<'_, A>>,
        output: &DeviceAllocationViewMut<'_, A>,
    ) -> Result<(), BackendError> {
        match (self.bias_dtype, position_bias) {
            (None, None) => {}
            (Some(dtype), Some(bias)) => {
                let alignment = if dtype == StoredDType::Bf16 { 2 } else { 4 };
                let operand = NumericalOperand::PositionBias;
                match check_read(device, bias, self.bias_bytes, alignment, operand) {
                    Ok(()) => {}
                    Err(error) => return Err(error),
                }
            }
            _ => {
                return Err(invalid(
                    NumericalPrimitive::CompressorPool,
                    NumericalGeometryFailure::Operands,
                ));
            }
        }
        for (view, bytes, alignment, operand) in [
            (values, self.value_bytes, 4, NumericalOperand::Value),
            (scores, self.value_bytes, 4, NumericalOperand::Scores),
        ] {
            match check_read(device, view, bytes, alignment, operand) {
                Ok(()) => {}
                Err(error) => return Err(error),
            }
        }
        check_write(device, output, self.output_bytes)
    }
}

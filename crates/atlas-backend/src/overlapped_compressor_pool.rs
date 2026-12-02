use crate::numerical::{
    NumericalGeometryFailure, NumericalOperand, NumericalPrimitive, check_read, check_write,
    invalid,
};
use crate::{
    BackendError, DeviceAllocation, DeviceAllocationView, DeviceAllocationViewMut, DeviceId,
    DeviceMemoryBackend,
};
use atlas_core::StoredDType;

pub struct PreviousPoolGroup<'a, A: DeviceAllocation> {
    pub values: DeviceAllocationView<'a, A>,
    pub scores: DeviceAllocationView<'a, A>,
}

/// Per output channel `c` there are `2 * ratio` terms, all in `f32`, never
/// fused:
///
/// 1. terms `0..ratio` come from the previous group at channel `c`:
///    `(value[r][c], score[r][c] + bias[r][c])`; with `previous` `None` (group
///    0) each is `(0.0, -inf)` and no previous operand is read;
/// 2. terms `ratio..2 * ratio` come from the current group at channel
///    `head_dim + c`: `(value[r][head_dim + c], score[r][head_dim + c] +
///    bias[r][head_dim + c])`;
/// 3. `m` is the `f32::max` fold of the term scores from negative infinity,
///    `e = exp(score - m)`, `total` the sum of `e` in term order from `0.0`,
///    `pooled = sum value * (e / total)` in term order from `0.0`.
///
/// This is the oracle's `pool_windows` with `overlap`; `expf` is the only
/// transcendental and its last bits may differ between the CPU and ROCm.
pub trait OverlappedCompressorPoolExecutionBackend: DeviceMemoryBackend {
    fn execute_overlapped_compressor_pool(
        &mut self,
        previous: Option<PreviousPoolGroup<'_, Self::Allocation>>,
        values: DeviceAllocationView<'_, Self::Allocation>,
        scores: DeviceAllocationView<'_, Self::Allocation>,
        position_bias: DeviceAllocationView<'_, Self::Allocation>,
        geometry: OverlappedCompressorPoolGeometry,
        output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError>;
    fn synchronize_overlapped_compressor_pool(&mut self) -> Result<(), BackendError>;
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct OverlappedCompressorPoolGeometry {
    ratio: u64,
    head_dim: u64,
    bias_dtype: StoredDType,
    plane_bytes: u64,
    bias_bytes: u64,
    output_bytes: u64,
}

impl OverlappedCompressorPoolGeometry {
    pub fn new(ratio: u64, head_dim: u64, bias_dtype: StoredDType) -> Result<Self, BackendError> {
        let primitive = NumericalPrimitive::OverlappedCompressorPool;
        if ratio == 0 || head_dim == 0 {
            return Err(invalid(primitive, NumericalGeometryFailure::ZeroDimension));
        }
        let bias_element_bytes: u64 = match bias_dtype {
            StoredDType::F32 => 4,
            StoredDType::Bf16 => 2,
            _ => return Err(BackendError::CompressorBiasDType { dtype: bias_dtype }),
        };
        let width = match head_dim.checked_mul(2) {
            Some(value) => value,
            None => return Err(invalid(primitive, NumericalGeometryFailure::Overflow)),
        };
        let elements = match ratio.checked_mul(width) {
            Some(value) => value,
            None => return Err(invalid(primitive, NumericalGeometryFailure::Overflow)),
        };
        let plane_bytes = match elements.checked_mul(4) {
            Some(value) => value,
            None => return Err(invalid(primitive, NumericalGeometryFailure::Overflow)),
        };
        let bias_bytes = match elements.checked_mul(bias_element_bytes) {
            Some(value) => value,
            None => return Err(invalid(primitive, NumericalGeometryFailure::Overflow)),
        };
        // `head_dim * 4 <= plane_bytes`, so the output size cannot overflow.
        Ok(Self {
            ratio,
            head_dim,
            bias_dtype,
            plane_bytes,
            bias_bytes,
            output_bytes: head_dim * 4,
        })
    }

    #[must_use]
    pub const fn ratio(self) -> u64 {
        self.ratio
    }

    #[must_use]
    pub const fn head_dim(self) -> u64 {
        self.head_dim
    }

    #[must_use]
    pub const fn bias_dtype(self) -> StoredDType {
        self.bias_dtype
    }

    #[must_use]
    pub const fn plane_bytes(self) -> u64 {
        self.plane_bytes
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
        previous: &Option<PreviousPoolGroup<'_, A>>,
        values: &DeviceAllocationView<'_, A>,
        scores: &DeviceAllocationView<'_, A>,
        position_bias: &DeviceAllocationView<'_, A>,
        output: &DeviceAllocationViewMut<'_, A>,
    ) -> Result<(), BackendError> {
        let bias_alignment = match self.bias_dtype {
            StoredDType::Bf16 => 2,
            _ => 4,
        };
        for (view, bytes, alignment, operand) in [
            (values, self.plane_bytes, 4, NumericalOperand::Value),
            (scores, self.plane_bytes, 4, NumericalOperand::Scores),
            (
                position_bias,
                self.bias_bytes,
                bias_alignment,
                NumericalOperand::PositionBias,
            ),
        ] {
            match check_read(device, view, bytes, alignment, operand) {
                Ok(()) => {}
                Err(error) => return Err(error),
            }
        }
        if let Some(group) = previous {
            for (view, operand) in [
                (&group.values, NumericalOperand::PreviousValues),
                (&group.scores, NumericalOperand::PreviousScores),
            ] {
                match check_read(device, view, self.plane_bytes, 4, operand) {
                    Ok(()) => {}
                    Err(error) => return Err(error),
                }
            }
        }
        check_write(device, output, self.output_bytes)
    }
}

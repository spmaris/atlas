use crate::numerical::{
    NumericalGeometryFailure, NumericalOperand, NumericalPrimitive, check_read, check_write,
    f32_bytes, invalid,
};
use crate::{
    BackendError, DeviceAllocation, DeviceAllocationView, DeviceAllocationViewMut, DeviceId,
    DeviceMemoryBackend,
};

/// Every row holds `heads * head_dimension` F32 values, head-major. Per head,
/// all in `f32`:
///
/// 1. `score_j = sum_c q[c] * k_j[c]`, a sequential sum from `0.0` in `c` order;
/// 2. `score_j /= sqrt(head_dimension as f32)`;
/// 3. `max = maximum of score_j`; `p_j = exp(score_j - max)`;
/// 4. `denominator = p_0 + p_1 + ...` in key order, starting from `p_0`;
/// 5. `weight_j = p_j / denominator`;
/// 6. `y[c] = weight_0 * v_0[c]`, then `+= weight_j * v_j[c]` in key order.
///
/// With one key the output is bit-identical to the single-token attention.
pub trait PrefixAttentionExecutionBackend: DeviceMemoryBackend {
    fn execute_prefix_attention(
        &mut self,
        query: DeviceAllocationView<'_, Self::Allocation>,
        keys: DeviceAllocationView<'_, Self::Allocation>,
        values: DeviceAllocationView<'_, Self::Allocation>,
        geometry: PrefixAttentionGeometry,
        output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError>;
    fn synchronize_prefix_attention(&mut self) -> Result<(), BackendError>;
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PrefixAttentionGeometry {
    heads: u64,
    head_dimension: u64,
    keys: u64,
    query_bytes: u64,
    plane_bytes: u64,
}

impl PrefixAttentionGeometry {
    pub fn new(heads: u64, head_dimension: u64, keys: u64) -> Result<Self, BackendError> {
        let primitive = NumericalPrimitive::PrefixAttention;
        if heads == 0 || head_dimension == 0 {
            return Err(invalid(primitive, NumericalGeometryFailure::ZeroDimension));
        }
        if keys == 0 {
            return Err(invalid(primitive, NumericalGeometryFailure::KeyCount));
        }
        let row_elements = match heads.checked_mul(head_dimension) {
            Some(value) => value,
            None => return Err(invalid(primitive, NumericalGeometryFailure::Overflow)),
        };
        let query_bytes = match f32_bytes(row_elements, primitive) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let plane_bytes = match query_bytes.checked_mul(keys) {
            Some(value) => value,
            None => return Err(invalid(primitive, NumericalGeometryFailure::Overflow)),
        };
        Ok(Self {
            heads,
            head_dimension,
            keys,
            query_bytes,
            plane_bytes,
        })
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
    pub const fn query_bytes(self) -> u64 {
        self.query_bytes
    }

    #[must_use]
    pub const fn plane_bytes(self) -> u64 {
        self.plane_bytes
    }

    pub fn validate<A: DeviceAllocation>(
        self,
        device: DeviceId,
        query: &DeviceAllocationView<'_, A>,
        keys: &DeviceAllocationView<'_, A>,
        values: &DeviceAllocationView<'_, A>,
        output: &DeviceAllocationViewMut<'_, A>,
    ) -> Result<(), BackendError> {
        for (view, bytes, operand) in [
            (query, self.query_bytes, NumericalOperand::Query),
            (keys, self.plane_bytes, NumericalOperand::Key),
            (values, self.plane_bytes, NumericalOperand::Value),
        ] {
            match check_read(device, view, bytes, 4, operand) {
                Ok(()) => {}
                Err(error) => return Err(error),
            }
        }
        check_write(device, output, self.query_bytes)
    }
}

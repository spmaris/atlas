use crate::hadamard_fp4::IndexerNumerics;
use crate::numerical::{
    NumericalGeometryFailure, NumericalOperand, NumericalPrimitive, check_read, check_write,
    f32_bytes, invalid,
};
use crate::{
    BackendError, DeviceAllocation, DeviceAllocationView, DeviceAllocationViewMut, DeviceId,
    DeviceMemoryBackend,
};

/// With `bf` the BF16 round under [`IndexerNumerics::UpstreamQat`] and the
/// identity under `F32`, per row, in `f32` and never fused:
///
/// 1. per head `h`: `dot = bf(dot_blocked(query[h], row))`, where the dot is
///    summed in 128-element blocks, each block from `0.0` in ascending order,
///    and the block partials added ascending from `0.0`;
/// 2. `total += bf(max(dot, 0.0) * head_weights[h])` over heads ascending from
///    `0.0`, `max` being `f32::max`;
/// 3. `score = bf(total)`.
///
/// Selecting the top-k stays on the host: the caller reads the scores back and
/// sorts by score descending, ties by ascending row index.
pub trait IndexerScoreExecutionBackend: DeviceMemoryBackend {
    fn execute_indexer_score(
        &mut self,
        query: DeviceAllocationView<'_, Self::Allocation>,
        head_weights: DeviceAllocationView<'_, Self::Allocation>,
        index_rows: DeviceAllocationView<'_, Self::Allocation>,
        geometry: IndexerScoreGeometry,
        output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError>;
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct IndexerScoreGeometry {
    heads: u64,
    head_dim: u64,
    rows: u64,
    numerics: IndexerNumerics,
    query_bytes: u64,
    weights_bytes: u64,
    rows_bytes: u64,
    output_bytes: u64,
}

impl IndexerScoreGeometry {
    pub fn new(
        heads: u64,
        head_dim: u64,
        rows: u64,
        numerics: IndexerNumerics,
    ) -> Result<Self, BackendError> {
        let primitive = NumericalPrimitive::IndexerScore;
        let query_elements = match heads.checked_mul(head_dim) {
            Some(value) => value,
            None => return Err(invalid(primitive, NumericalGeometryFailure::Overflow)),
        };
        let rows_elements = match rows.checked_mul(head_dim) {
            Some(value) => value,
            None => return Err(invalid(primitive, NumericalGeometryFailure::Overflow)),
        };
        // Each size is checked nonzero and `* 4` overflow-free by `f32_bytes`.
        let query_bytes = match f32_bytes(query_elements, primitive) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let rows_bytes = match f32_bytes(rows_elements, primitive) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let weights_bytes = match f32_bytes(heads, primitive) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let output_bytes = match f32_bytes(rows, primitive) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        Ok(Self {
            heads,
            head_dim,
            rows,
            numerics,
            query_bytes,
            weights_bytes,
            rows_bytes,
            output_bytes,
        })
    }

    #[must_use]
    pub const fn heads(self) -> u64 {
        self.heads
    }

    #[must_use]
    pub const fn head_dim(self) -> u64 {
        self.head_dim
    }

    #[must_use]
    pub const fn rows(self) -> u64 {
        self.rows
    }

    #[must_use]
    pub const fn numerics(self) -> IndexerNumerics {
        self.numerics
    }

    #[must_use]
    pub const fn query_bytes(self) -> u64 {
        self.query_bytes
    }

    #[must_use]
    pub const fn weights_bytes(self) -> u64 {
        self.weights_bytes
    }

    #[must_use]
    pub const fn rows_bytes(self) -> u64 {
        self.rows_bytes
    }

    #[must_use]
    pub const fn output_bytes(self) -> u64 {
        self.output_bytes
    }

    pub fn validate<A: DeviceAllocation>(
        self,
        device: DeviceId,
        query: &DeviceAllocationView<'_, A>,
        head_weights: &DeviceAllocationView<'_, A>,
        index_rows: &DeviceAllocationView<'_, A>,
        output: &DeviceAllocationViewMut<'_, A>,
    ) -> Result<(), BackendError> {
        for (view, bytes, operand) in [
            (query, self.query_bytes, NumericalOperand::Query),
            (head_weights, self.weights_bytes, NumericalOperand::Weights),
            (index_rows, self.rows_bytes, NumericalOperand::Key),
        ] {
            match check_read(device, view, bytes, 4, operand) {
                Ok(()) => {}
                Err(error) => return Err(error),
            }
        }
        check_write(device, output, self.output_bytes)
    }
}

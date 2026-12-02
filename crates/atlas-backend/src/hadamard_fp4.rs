use crate::numerical::{
    NumericalGeometryFailure, NumericalPrimitive, check_write, f32_bytes, invalid,
};
use crate::{
    BackendError, DeviceAllocation, DeviceAllocationViewMut, DeviceId, DeviceMemoryBackend,
};

pub const MAX_HADAMARD_ROW: u64 = 1024;
pub const FP4_QUANT_BLOCK: u64 = 32;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum IndexerNumerics {
    F32,
    UpstreamQat,
}

/// Per row, in `f32` and never fused:
///
/// 1. for `half = 1, 2, 4, ..` below `row_len`, every pair `(i, i + half)` in a
///    `2 * half` group becomes `(a + b, a - b)`;
/// 2. every value is multiplied by `scale = (row_len as f64).powf(-0.5) as f32`,
///    then rounded to BF16 under `UpstreamQat`;
/// 3. `UpstreamQat` only: per 32-element block `amax` is the `f32::max` fold of
///    absolute values from `0.0`, `scale = fp4_round_scale(max(amax, 6 *
///    f32::MIN_POSITIVE))` (the power of two at or above `amax / 6`), each
///    element is `bf16(round_to_e2m1(clamp(x / scale, -6, 6)) * scale)` with
///    ties to the even code.
///
/// This is the oracle's `hadamard_rotate` followed by `fake_quant_fp4`. Every
/// step is correctly rounded or integer arithmetic, so the CPU and ROCm agree
/// bit for bit.
pub trait HadamardFp4ExecutionBackend: DeviceMemoryBackend {
    fn execute_hadamard_fp4(
        &mut self,
        rows: DeviceAllocationViewMut<'_, Self::Allocation>,
        geometry: HadamardFp4Geometry,
    ) -> Result<(), BackendError>;
    fn synchronize_hadamard_fp4(&mut self) -> Result<(), BackendError>;
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HadamardFp4Geometry {
    rows: u64,
    row_len: u64,
    numerics: IndexerNumerics,
    bytes: u64,
    scale: f32,
}

impl HadamardFp4Geometry {
    pub fn new(rows: u64, row_len: u64, numerics: IndexerNumerics) -> Result<Self, BackendError> {
        let primitive = NumericalPrimitive::HadamardFp4;
        if rows == 0 || row_len == 0 {
            return Err(invalid(primitive, NumericalGeometryFailure::ZeroDimension));
        }
        if !row_len.is_power_of_two() {
            return Err(invalid(primitive, NumericalGeometryFailure::PowerOfTwo));
        }
        if row_len > MAX_HADAMARD_ROW {
            return Err(invalid(primitive, NumericalGeometryFailure::RowLimit));
        }
        if numerics == IndexerNumerics::UpstreamQat && !row_len.is_multiple_of(FP4_QUANT_BLOCK) {
            return Err(invalid(primitive, NumericalGeometryFailure::Block));
        }
        let elements = match rows.checked_mul(row_len) {
            Some(value) => value,
            None => return Err(invalid(primitive, NumericalGeometryFailure::Overflow)),
        };
        let bytes = match f32_bytes(elements, primitive) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        // `row_len <= MAX_HADAMARD_ROW`, so it converts; the oracle's
        // `(n as f64).powf(-0.5) as f32`, evaluated once on the host so every
        // backend multiplies by the same `f32`.
        let scale = match u32::try_from(row_len) {
            Ok(n) => f64::from(n).powf(-0.5) as f32,
            Err(_) => return Err(invalid(primitive, NumericalGeometryFailure::RowLimit)),
        };
        Ok(Self {
            rows,
            row_len,
            numerics,
            bytes,
            scale,
        })
    }

    #[must_use]
    pub const fn rows(self) -> u64 {
        self.rows
    }

    #[must_use]
    pub const fn row_len(self) -> u64 {
        self.row_len
    }

    #[must_use]
    pub const fn numerics(self) -> IndexerNumerics {
        self.numerics
    }

    #[must_use]
    pub const fn bytes(self) -> u64 {
        self.bytes
    }

    #[must_use]
    pub const fn scale(self) -> f32 {
        self.scale
    }

    pub fn validate<A: DeviceAllocation>(
        self,
        device: DeviceId,
        rows: &DeviceAllocationViewMut<'_, A>,
    ) -> Result<(), BackendError> {
        check_write(device, rows, self.bytes)
    }
}

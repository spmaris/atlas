use crate::numerical::{NumericalGeometryFailure, NumericalPrimitive, invalid};
use crate::{
    BackendError, DeviceAllocation, DeviceAllocationView, DeviceAllocationViewMut, DeviceId,
    DeviceMemoryBackend,
};

pub const MAX_GATHER_ROWS: u64 = 512;

/// Every index is checked against the source row count, and the geometry and
/// spans before any write; a refusal leaves the destination untouched. The
/// source and destination are different allocations (a shared and a unique
/// borrow cannot alias), so no overlap handling exists.
pub trait RowGatherExecutionBackend: DeviceMemoryBackend {
    fn execute_row_gather(
        &mut self,
        source: DeviceAllocationView<'_, Self::Allocation>,
        indices: &[u32],
        geometry: RowGatherGeometry,
        destination: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError>;
    fn synchronize_row_gather(&mut self) -> Result<(), BackendError>;
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RowGatherGeometry {
    row_bytes: u64,
    source_rows: u64,
    count: u64,
    source_bytes: u64,
    destination_bytes: u64,
}

impl RowGatherGeometry {
    pub fn new(row_bytes: u64, source_rows: u64, count: u64) -> Result<Self, BackendError> {
        let primitive = NumericalPrimitive::RowGather;
        if row_bytes == 0 || source_rows == 0 || count == 0 {
            return Err(invalid(primitive, NumericalGeometryFailure::ZeroDimension));
        }
        if count > MAX_GATHER_ROWS {
            return Err(invalid(primitive, NumericalGeometryFailure::RowLimit));
        }
        let source_bytes = match row_bytes.checked_mul(source_rows) {
            Some(value) => value,
            None => return Err(invalid(primitive, NumericalGeometryFailure::Overflow)),
        };
        let destination_bytes = match row_bytes.checked_mul(count) {
            Some(value) => value,
            None => return Err(invalid(primitive, NumericalGeometryFailure::Overflow)),
        };
        Ok(Self {
            row_bytes,
            source_rows,
            count,
            source_bytes,
            destination_bytes,
        })
    }

    #[must_use]
    pub const fn row_bytes(self) -> u64 {
        self.row_bytes
    }

    #[must_use]
    pub const fn source_rows(self) -> u64 {
        self.source_rows
    }

    #[must_use]
    pub const fn count(self) -> u64 {
        self.count
    }

    #[must_use]
    pub const fn source_bytes(self) -> u64 {
        self.source_bytes
    }

    #[must_use]
    pub const fn destination_bytes(self) -> u64 {
        self.destination_bytes
    }

    pub fn validate<A: DeviceAllocation>(
        self,
        device: DeviceId,
        source: &DeviceAllocationView<'_, A>,
        indices: &[u32],
        destination: &DeviceAllocationViewMut<'_, A>,
    ) -> Result<(), BackendError> {
        for actual in [source.device_id(), destination.device_id()] {
            if actual != device {
                return Err(BackendError::AllocationDeviceMismatch {
                    expected: device,
                    actual,
                });
            }
        }
        for (view_length, expected, operand) in [
            (
                source.length(),
                self.source_bytes,
                crate::NumericalOperand::Input,
            ),
            (
                destination.length(),
                self.destination_bytes,
                crate::NumericalOperand::Output,
            ),
        ] {
            if view_length != expected {
                return Err(BackendError::NumericalSpan {
                    operand,
                    expected,
                    actual: view_length,
                });
            }
        }
        let supplied = u64::try_from(indices.len()).unwrap_or(u64::MAX);
        if supplied != self.count {
            return Err(BackendError::RowGatherIndexCount {
                expected: self.count,
                actual: supplied,
            });
        }
        for (position, index) in indices.iter().enumerate() {
            if u64::from(*index) >= self.source_rows {
                return Err(BackendError::RowGatherIndexOutOfRange {
                    position: u64::try_from(position).unwrap_or(u64::MAX),
                    index: *index,
                    rows: self.source_rows,
                });
            }
        }
        Ok(())
    }
}

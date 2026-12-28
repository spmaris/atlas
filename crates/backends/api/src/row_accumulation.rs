use crate::numerical::{check_read, check_write, invalid};
use crate::packed_f4_rows::{check_row_count, row_bytes};
use crate::{
    BackendError, DeviceAllocation, DeviceAllocationView, DeviceAllocationViewMut, DeviceId,
    DeviceMemoryBackend, NumericalGeometryFailure, NumericalOperand, NumericalPrimitive,
};

/// What happens to one contribution row.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RowContribution {
    /// The first term of sum row `row`: copied, so that -0.0 stays -0.0.
    First { row: u32 },
    /// A later term: `sum = sum + contribution`, one rounded F32 addition.
    Next { row: u32 },
}

impl RowContribution {
    /// The sum row it goes to.
    #[must_use]
    pub const fn row(self) -> u32 {
        match self {
            Self::First { row } | Self::Next { row } => row,
        }
    }
}

/// `sum_rows` rows of `features` running F32 sums.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RowAccumulationGeometry {
    features: u64,
    sum_rows: u64,
    sum_bytes: u64,
}

impl RowAccumulationGeometry {
    pub fn new(features: u64, sum_rows: u64) -> Result<Self, BackendError> {
        let primitive = NumericalPrimitive::Residual;
        if features == 0 || sum_rows == 0 {
            return Err(invalid(primitive, NumericalGeometryFailure::ZeroDimension));
        }
        match row_bytes(features, sum_rows, primitive) {
            Ok(sum_bytes) => Ok(Self {
                features,
                sum_rows,
                sum_bytes,
            }),
            Err(error) => Err(error),
        }
    }
    #[must_use]
    pub const fn features(self) -> u64 {
        self.features
    }
    #[must_use]
    pub const fn sum_rows(self) -> u64 {
        self.sum_rows
    }
    #[must_use]
    pub const fn sum_bytes(self) -> u64 {
        self.sum_bytes
    }

    /// Checks one call. A sum row may be named once only: the rows of a call have
    /// no order among themselves.
    pub fn validate<A: DeviceAllocation>(
        self,
        device: DeviceId,
        contributions: &DeviceAllocationView<'_, A>,
        rows: &[RowContribution],
        sums: &DeviceAllocationViewMut<'_, A>,
    ) -> Result<(), BackendError> {
        let primitive = NumericalPrimitive::Residual;
        let used = match check_row_count(rows.len(), primitive) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        for (position, contribution) in rows.iter().enumerate() {
            let row = contribution.row();
            if u64::from(row) >= self.sum_rows {
                return Err(BackendError::ExpertRowOutOfRange {
                    row,
                    rows: self.sum_rows,
                });
            }
            if rows[..position].iter().any(|earlier| earlier.row() == row) {
                return Err(BackendError::RepeatedSumRow { row });
            }
        }
        let bytes = match row_bytes(self.features, used, primitive) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        match check_read(device, contributions, bytes, 4, NumericalOperand::Input) {
            Ok(()) => check_write(device, sums, self.sum_bytes),
            Err(error) => Err(error),
        }
    }
}

/// Adds one expert's contributions to the running sums of the rows that chose it.
pub trait RowAccumulationExecutionBackend: DeviceMemoryBackend {
    /// Row `k` of `contributions` goes where `rows[k]` says; other sum rows stay
    /// as they are.
    fn execute_row_accumulation(
        &mut self,
        contributions: DeviceAllocationView<'_, Self::Allocation>,
        rows: &[RowContribution],
        geometry: RowAccumulationGeometry,
        sums: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError>;
}

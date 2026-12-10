use crate::numerical::{NumericalGeometryFailure, NumericalOperand, NumericalPrimitive, invalid};
use crate::{
    BackendError, DeviceAllocation, DeviceAllocationView, DeviceAllocationViewMut, DeviceId,
    DeviceMemoryBackend,
};

/// Both spans must be nonzero and of equal length. They belong to different
/// allocations (a shared and a unique borrow cannot alias), so no overlap
/// handling exists.
pub trait DeviceCopyExecutionBackend: DeviceMemoryBackend {
    fn execute_device_copy(
        &mut self,
        source: DeviceAllocationView<'_, Self::Allocation>,
        destination: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError>;
}

pub fn validate_device_copy<A: DeviceAllocation>(
    device: DeviceId,
    source: &DeviceAllocationView<'_, A>,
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
    if source.length() == 0 || destination.length() == 0 {
        return Err(invalid(
            NumericalPrimitive::DeviceCopy,
            NumericalGeometryFailure::ZeroDimension,
        ));
    }
    if source.length() != destination.length() {
        return Err(BackendError::NumericalSpan {
            operand: NumericalOperand::Output,
            expected: source.length(),
            actual: destination.length(),
        });
    }
    Ok(())
}

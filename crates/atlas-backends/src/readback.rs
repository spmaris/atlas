use crate::{BackendError, DeviceAllocation, DeviceAllocationView, DeviceId, DeviceMemoryBackend};

pub trait BoundedF32ReadbackBackend: DeviceMemoryBackend {
    fn read_f32_slice(
        &mut self,
        source: DeviceAllocationView<'_, Self::Allocation>,
        output: &mut [f32],
    ) -> Result<(), BackendError>;

    fn synchronize_f32_readback(&mut self) -> Result<(), BackendError>;
}

pub(crate) fn validate<A: DeviceAllocation>(
    device: DeviceId,
    source: &DeviceAllocationView<'_, A>,
    count: usize,
) -> Result<u64, BackendError> {
    crate::routing::validate(device, source, count)
}

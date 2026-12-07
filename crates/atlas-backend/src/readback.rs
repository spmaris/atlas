use crate::{BackendError, DeviceAllocation, DeviceAllocationView, DeviceId, DeviceMemoryBackend};

pub trait BoundedF32ReadbackBackend: DeviceMemoryBackend {
    /// The caller must `wait` before publishing any token selection derived from `output`.
    fn read_f32_slice(
        &mut self,
        source: DeviceAllocationView<'_, Self::Allocation>,
        output: &mut [f32],
    ) -> Result<(), BackendError>;
}

pub fn validate<A: DeviceAllocation>(
    device: DeviceId,
    source: &DeviceAllocationView<'_, A>,
    count: usize,
) -> Result<u64, BackendError> {
    crate::routing::validate(device, source, count)
}

use crate::{BackendError, DeviceAllocation, DeviceAllocationView, DeviceId, DeviceMemoryBackend};
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RouterReadbackOperation {
    Copy,
    Synchronize,
}
pub trait RouterScoreReadbackBackend: DeviceMemoryBackend {
    /// The caller must `wait` before publishing a routing decision.
    fn read_router_scores(
        &mut self,
        scores: DeviceAllocationView<'_, Self::Allocation>,
        output: &mut [f32],
    ) -> Result<(), BackendError>;
}
pub fn validate<A: DeviceAllocation>(
    device: DeviceId,
    scores: &DeviceAllocationView<'_, A>,
    count: usize,
) -> Result<u64, BackendError> {
    let count = match u64::try_from(count) {
        Ok(v) => v,
        Err(_) => return Err(BackendError::RouterScoreGeometry),
    };
    let bytes = match count.checked_mul(4) {
        Some(v) if v != 0 => v,
        _ => return Err(BackendError::RouterScoreGeometry),
    };
    match crate::numerical::check_read(device, scores, bytes, 4, crate::NumericalOperand::Input) {
        Ok(()) => Ok(bytes),
        Err(e) => Err(e),
    }
}

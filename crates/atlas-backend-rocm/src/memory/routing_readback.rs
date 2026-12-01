use super::*;
use atlas_backend::BoundedF32ReadbackBackend;
use atlas_backend::implementer::{readback, routing};
use atlas_backend::{RouterReadbackOperation, RouterScoreReadbackBackend};
fn status(operation: RouterReadbackOperation, status: i32) -> Result<(), BackendError> {
    if status == 0 {
        return Ok(());
    }
    let (name, message) = hip_error_text(status);
    Err(BackendError::HipRouterReadbackStatus {
        operation,
        status,
        name,
        message,
    })
}
impl RouterScoreReadbackBackend for RocmDeviceMemory {
    fn read_router_scores(
        &mut self,
        scores: DeviceAllocationView<'_, Self::Allocation>,
        output: &mut [f32],
    ) -> Result<(), BackendError> {
        let bytes = match routing::validate(self.device.id(), &scores, output.len()) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let resource = match scores.allocation().resource.as_ref() {
            Some(v) => v,
            None => {
                return Err(BackendError::AllocationAlreadyReleased {
                    device: scores.device_id(),
                });
            }
        };
        match bind_device(self.ordinal) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        // SAFETY: checked live, aligned F32 view on the bound device has exactly
        // output.len()*4 bytes. The unique host slice is writable for that count;
        // HIP's blocking D2H call retains neither pointer after return. The caller
        // additionally synchronizes before publishing any decision.
        let value = unsafe {
            super::super::ffi::atlas_hip_copy_d2h_v1(
                output.as_mut_ptr().cast(),
                resource.pointer,
                scores.offset(),
                bytes,
            )
        };
        status(RouterReadbackOperation::Copy, value)
    }
    fn synchronize_router_score_readback(&mut self) -> Result<(), BackendError> {
        match bind_device(self.ordinal) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        // SAFETY: pointer-free ABI synchronizes the explicitly bound device.
        let value = unsafe { super::super::ffi::atlas_hip_synchronize_v1() };
        status(RouterReadbackOperation::Synchronize, value)
    }
}

impl BoundedF32ReadbackBackend for RocmDeviceMemory {
    fn read_f32_slice(
        &mut self,
        source: DeviceAllocationView<'_, Self::Allocation>,
        output: &mut [f32],
    ) -> Result<(), BackendError> {
        let bytes = match readback::validate(self.device.id(), &source, output.len()) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let resource = match source.allocation().resource.as_ref() {
            Some(v) => v,
            None => {
                return Err(BackendError::AllocationAlreadyReleased {
                    device: source.device_id(),
                });
            }
        };
        match bind_device(self.ordinal) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        // SAFETY: checked live, aligned F32 view on the bound device has exactly
        // output.len()*4 bytes. The unique host slice is writable for that count;
        // HIP's blocking D2H call retains neither pointer after return. The caller
        // additionally synchronizes before publishing any token selection.
        let value = unsafe {
            super::super::ffi::atlas_hip_copy_d2h_v1(
                output.as_mut_ptr().cast(),
                resource.pointer,
                source.offset(),
                bytes,
            )
        };
        status(RouterReadbackOperation::Copy, value)
    }

    fn synchronize_f32_readback(&mut self) -> Result<(), BackendError> {
        <Self as RouterScoreReadbackBackend>::synchronize_router_score_readback(self)
    }
}

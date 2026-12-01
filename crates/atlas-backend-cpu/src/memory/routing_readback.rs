use super::*;
use atlas_backend::implementer::{readback, routing};
use atlas_backend::{
    BoundedF32ReadbackBackend, RouterReadbackOperation, RouterScoreReadbackBackend,
};
impl ReferenceDeviceMemory {
    fn begin_router_readback(
        &mut self,
        operation: RouterReadbackOperation,
        serial: Option<AllocationSerial>,
        offset: u64,
        byte_len: u64,
    ) -> Result<(), BackendError> {
        let index = match operation {
            RouterReadbackOperation::Copy => 0,
            RouterReadbackOperation::Synchronize => 1,
        };
        let call = match self.router_readback_calls[index].checked_add(1) {
            Some(v) => v,
            None => return Err(BackendError::NumericalCallCounterOverflow),
        };
        self.router_readback_calls[index] = call;
        if self.faults.router_readback[index] == Some(call) {
            match record_execution(
                &self.journal,
                ReferenceEvent {
                    operation: ReferenceOperation::RouterReadback(operation),
                    allocation: serial,
                    offset,
                    byte_len,
                    outcome: DeviceMemoryOutcome::Failed,
                    release_kind: None,
                },
            ) {
                Ok(()) => {}
                Err(e) => return Err(e),
            }
            return Err(BackendError::ReferenceRouterReadbackFault { operation, call });
        }
        Ok(())
    }
}
impl RouterScoreReadbackBackend for ReferenceDeviceMemory {
    fn read_router_scores(
        &mut self,
        scores: DeviceAllocationView<'_, Self::Allocation>,
        output: &mut [f32],
    ) -> Result<(), BackendError> {
        let bytes = match routing::validate(self.device.id(), &scores, output.len()) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let data = match scores.allocation().resource.as_ref() {
            Some(v) => v,
            None => {
                return Err(BackendError::AllocationAlreadyReleased {
                    device: scores.device_id(),
                });
            }
        };
        let start = match device_length_to_usize(scores.offset()) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let serial = scores.allocation().serial;
        match self.begin_router_readback(
            RouterReadbackOperation::Copy,
            Some(serial),
            scores.offset(),
            bytes,
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        for (i, value) in output.iter_mut().enumerate() {
            let index = start + i * 4;
            *value = f32::from_le_bytes([
                data[index],
                data[index + 1],
                data[index + 2],
                data[index + 3],
            ]);
        }
        record_execution(
            &self.journal,
            ReferenceEvent {
                operation: ReferenceOperation::RouterReadback(RouterReadbackOperation::Copy),
                allocation: Some(serial),
                offset: scores.offset(),
                byte_len: bytes,
                outcome: DeviceMemoryOutcome::Completed,
                release_kind: None,
            },
        )
    }
    fn synchronize_router_score_readback(&mut self) -> Result<(), BackendError> {
        match self.begin_router_readback(RouterReadbackOperation::Synchronize, None, 0, 0) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        record_execution(
            &self.journal,
            ReferenceEvent {
                operation: ReferenceOperation::RouterReadback(RouterReadbackOperation::Synchronize),
                allocation: None,
                offset: 0,
                byte_len: 0,
                outcome: DeviceMemoryOutcome::Completed,
                release_kind: None,
            },
        )
    }
}

impl BoundedF32ReadbackBackend for ReferenceDeviceMemory {
    fn read_f32_slice(
        &mut self,
        source: DeviceAllocationView<'_, Self::Allocation>,
        output: &mut [f32],
    ) -> Result<(), BackendError> {
        let bytes = match readback::validate(self.device.id(), &source, output.len()) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let data = match source.allocation().resource.as_ref() {
            Some(v) => v,
            None => {
                return Err(BackendError::AllocationAlreadyReleased {
                    device: source.device_id(),
                });
            }
        };
        let start = match device_length_to_usize(source.offset()) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let serial = source.allocation().serial;
        match self.begin_router_readback(
            RouterReadbackOperation::Copy,
            Some(serial),
            source.offset(),
            bytes,
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        for (i, value) in output.iter_mut().enumerate() {
            let index = start + i * 4;
            *value = f32::from_le_bytes([
                data[index],
                data[index + 1],
                data[index + 2],
                data[index + 3],
            ]);
        }
        record_execution(
            &self.journal,
            ReferenceEvent {
                operation: ReferenceOperation::RouterReadback(RouterReadbackOperation::Copy),
                allocation: Some(serial),
                offset: source.offset(),
                byte_len: bytes,
                outcome: DeviceMemoryOutcome::Completed,
                release_kind: None,
            },
        )
    }

    fn synchronize_f32_readback(&mut self) -> Result<(), BackendError> {
        <Self as RouterScoreReadbackBackend>::synchronize_router_score_readback(self)
    }
}

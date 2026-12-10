use super::*;
use atlas_backend::AsyncF32ReadbackBackend;

/// The values a reference readback already copied; there is no queue to wait on.
pub struct ReferencePendingReadback {
    values: Vec<f32>,
}

impl AsyncF32ReadbackBackend for ReferenceDeviceMemory {
    type Pending = ReferencePendingReadback;

    fn begin_read_f32(
        &mut self,
        source: DeviceAllocationView<'_, Self::Allocation>,
        count: usize,
    ) -> Result<Self::Pending, BackendError> {
        let mut values = Vec::new();
        if let Err(source) = values.try_reserve_exact(count) {
            return Err(BackendError::HostBufferAllocationFailed {
                byte_len: count as u64 * 4,
                source,
            });
        }
        values.resize(count, 0.0);
        match self.read_f32_slice(source, &mut values) {
            Ok(()) => Ok(ReferencePendingReadback { values }),
            Err(error) => Err(error),
        }
    }

    fn finish_read_f32(
        &mut self,
        pending: Self::Pending,
        output: &mut [f32],
    ) -> Result<(), BackendError> {
        if pending.values.len() != output.len() {
            return Err(BackendError::AsyncReadbackTicket);
        }
        output.copy_from_slice(&pending.values);
        Ok(())
    }
}

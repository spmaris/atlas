use crate::{BackendError, DeviceAllocationView, DeviceMemoryBackend};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AsyncReadbackOperation {
    HostAllocate,
    EventCreate,
    Copy,
    EventRecord,
    EventSynchronize,
}

pub trait AsyncF32ReadbackBackend: DeviceMemoryBackend {
    /// Handle of one begun readback. `finish_read_f32` consumes it; a backend
    /// owns the host buffer behind it, so only the latest begun readback can
    /// be finished.
    type Pending;

    /// Enqueues a copy of the first `count` F32 values of `source`, ordered
    /// after all work enqueued before this call, and returns without waiting.
    /// Work enqueued afterwards may run while the host proceeds.
    fn begin_read_f32(
        &mut self,
        source: DeviceAllocationView<'_, Self::Allocation>,
        count: usize,
    ) -> Result<Self::Pending, BackendError>;

    /// Blocks until the copy of `pending` is complete, not until later work
    /// is, then writes the values to `output`, whose length must equal the
    /// `count` that was begun.
    fn finish_read_f32(
        &mut self,
        pending: Self::Pending,
        output: &mut [f32],
    ) -> Result<(), BackendError>;
}

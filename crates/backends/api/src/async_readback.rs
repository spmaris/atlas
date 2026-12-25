use crate::{
    BackendError, DeviceAllocationView, DeviceMemoryBackend, GreedyPick, pick_greedy_logit,
    pick_top1,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AsyncReadbackOperation {
    HostAllocate,
    EventCreate,
    Copy,
    EventRecord,
    EventSynchronize,
    Argmax,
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

    /// Like `finish_read_f32`, but returns the `count` begun values split into
    /// consecutive rows of `row` values. `count` must be the begun count, a
    /// multiple of `row`, and `row` must be non-zero.
    fn finish_read_f32_rows(
        &mut self,
        pending: Self::Pending,
        count: usize,
        row: usize,
    ) -> Result<Vec<Vec<f32>>, BackendError> {
        if row == 0 || !count.is_multiple_of(row) {
            return Err(BackendError::AsyncReadbackTicket);
        }
        let mut flat = Vec::new();
        if let Err(source) = flat.try_reserve_exact(count) {
            return Err(BackendError::HostBufferAllocationFailed {
                byte_len: count as u64 * 4,
                source,
            });
        }
        flat.resize(count, 0.0);
        match self.finish_read_f32(pending, &mut flat) {
            Ok(()) => Ok(flat.chunks(row).map(<[f32]>::to_vec).collect()),
            Err(error) => Err(error),
        }
    }

    /// The greedy pick, and a token pick's logit (zero for a non-finite pick), of each of `rows` consecutive rows of `vocabulary` F32
    /// logits at the start of `logits`, waiting for the device. Per row, the
    /// lowest non-finite index with its bits, else the lowest index of the
    /// maximum. This reads the logits back; a backend may reduce on the device.
    fn greedy_rows(
        &mut self,
        logits: DeviceAllocationView<'_, Self::Allocation>,
        vocabulary: usize,
        rows: usize,
    ) -> Result<Vec<(GreedyPick, f32)>, BackendError> {
        let count = vocabulary
            .checked_mul(rows)
            .ok_or(BackendError::AsyncReadbackTicket)?;
        let pending = self.begin_read_f32(logits, count)?;
        let all = self.finish_read_f32_rows(pending, count, vocabulary)?;
        all.iter()
            .map(|row| pick_greedy_logit(row).ok_or(BackendError::AsyncReadbackTicket))
            .collect()
    }

    /// Like `greedy_rows`, with each token pick's softmax probability
    /// `1 / sum(exp(v - top))` in F32 (zero for a non-finite pick). This reads
    /// the logits back; a backend may reduce on the device, summing in another
    /// order.
    fn top1_rows(
        &mut self,
        logits: DeviceAllocationView<'_, Self::Allocation>,
        vocabulary: usize,
        rows: usize,
    ) -> Result<Vec<(GreedyPick, f32)>, BackendError> {
        let count = vocabulary
            .checked_mul(rows)
            .ok_or(BackendError::AsyncReadbackTicket)?;
        let pending = self.begin_read_f32(logits, count)?;
        let all = self.finish_read_f32_rows(pending, count, vocabulary)?;
        all.iter()
            .map(|row| pick_top1(row).ok_or(BackendError::AsyncReadbackTicket))
            .collect()
    }
}

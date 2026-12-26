//! Pooled buffers that join the rows of one walk. The pool reuses a buffer only
//! at its exact length, so each of these has one length per use, whatever the
//! number of rows: a length per row count would add a buffer for every new count.

use atlas_backend::{
    DeviceAllocation, DeviceAllocationView, DeviceAllocationViewMut, ModelBackend,
};

use super::kernels::{Kernels, Site, step, undo, undo_bk};
use super::state::{Qwen4State, Scratch};
use super::streams::Qwen4Streams;
use crate::{Runtime, RuntimeError};

/// Rows of one stream the n-gram embedding takes in one backend call.
pub(in crate::runtime) const NGRAM_CHUNK_ROWS: usize = 64;

impl<A> Scratch<A> {
    /// The pool of `streams` sequences of `context` rows each.
    pub(super) fn shared_by(streams: u64, context: u64) -> Self {
        Self {
            streams,
            context,
            ..Self::default()
        }
    }
}

/// The first `bytes` of `a`; what follows is left over from an earlier use.
pub(super) fn part<A: DeviceAllocation>(
    site: Site,
    op: usize,
    a: &A,
    bytes: u64,
) -> Result<DeviceAllocationView<'_, A>, RuntimeError> {
    DeviceAllocationView::new(a, 0, bytes).map_err(|error| site.err(op, error))
}

/// `part` to write to.
pub(super) fn part_mut<A: DeviceAllocation>(
    site: Site,
    op: usize,
    a: &mut A,
    bytes: u64,
) -> Result<DeviceAllocationViewMut<'_, A>, RuntimeError> {
    DeviceAllocationViewMut::new(a, 0, bytes).map_err(|error| site.err(op, error))
}

impl<B: ModelBackend> Kernels<'_, B> {
    /// Rows a buffer for `rows` rows has room for: the most a prompt chunk or a
    /// decode step of this pool's sequences walks together.
    pub(super) fn row_room(&self, rows: usize) -> u64 {
        self.prompt_chunk
            .min(self.pool.context)
            .max(self.pool.streams)
            .max(rows as u64)
    }

    /// Rows a buffer of joined logits has room for. A row is as wide as the
    /// vocabulary, so there is room for the streams only; a lone sequence that
    /// wants several rows' logits gets the next power of two.
    pub(super) fn logits_room(&self, rows: usize) -> u64 {
        let rows = rows as u64;
        match rows <= self.pool.streams {
            true => self.pool.streams,
            false => rows.next_power_of_two().min(self.row_room(rows as usize)),
        }
    }

    /// `upload` of the n-gram rows `bytes` of `rows` tokens, `width` bytes each.
    pub(super) fn upload_ngram_rows(
        &mut self,
        bytes: &[u8],
        rows: usize,
        width: u64,
    ) -> Result<B::Allocation, RuntimeError> {
        let room = self
            .row_room(rows)
            .min(NGRAM_CHUNK_ROWS as u64)
            .max(self.pool.streams)
            .max(rows as u64);
        let length = room * width;
        if bytes.len() as u64 > length {
            return Err(RuntimeError::ForwardContract);
        }
        let mut a = step!(self.take(Site::Stream, length));
        let mut held = Vec::new();
        undo_bk!(
            self,
            held + a,
            Site::Stream,
            self.memory
                .populate_device_allocation_from_host(&mut a, 0, bytes)
        );
        Ok(a)
    }
}

impl<B: ModelBackend> Runtime<B> {
    /// Test hook: fills every free buffer of the state's pool with NaN bytes, so
    /// that a read of what an earlier use left there shows. Returns their bytes.
    #[doc(hidden)]
    pub fn poison_qwen4_pool(
        &mut self,
        state: &mut Qwen4State<B::Allocation>,
    ) -> Result<u64, RuntimeError> {
        self.poison_pool(&mut state.scratch)
    }

    /// `poison_qwen4_pool` for the pool a stream set shares.
    #[doc(hidden)]
    pub fn poison_qwen4_streams_pool(
        &mut self,
        streams: &mut Qwen4Streams<B::Allocation>,
    ) -> Result<u64, RuntimeError> {
        self.poison_pool(&mut streams.scratch)
    }

    /// `poison_qwen4_pool` for the sequence kept between generations.
    #[doc(hidden)]
    pub fn poison_retained_pool(&mut self) -> Result<u64, RuntimeError> {
        let Some(mut held) = self.retained.held.take() else {
            return Ok(0);
        };
        let poisoned = self.poison_pool(&mut held.state.scratch);
        self.retained.held = Some(held);
        poisoned
    }

    fn poison_pool(&mut self, pool: &mut Scratch<B::Allocation>) -> Result<u64, RuntimeError> {
        let mut poisoned = 0;
        for a in pool.free.values_mut().flatten() {
            let nan = vec![0xFF_u8; usize::try_from(a.byte_len()).unwrap_or(usize::MAX)];
            match self
                .device_memory
                .populate_device_allocation_from_host(a, 0, &nan)
            {
                Ok(()) => poisoned += a.byte_len(),
                Err(error) => return Err(Site::Stream.err(0, error)),
            }
        }
        Ok(poisoned)
    }
}

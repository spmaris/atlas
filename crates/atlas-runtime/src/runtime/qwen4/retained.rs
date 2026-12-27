use atlas_backend::{DeviceAllocation, ModelBackend};
use atlas_core::{KvCacheId, TokenId};

use super::kernels::Site;
use super::mark::{Qwen4Mark, row_addressed};
use super::parking::Parking;
use super::state::Qwen4State;
use crate::runtime::forward::HeldCaches;
use crate::{Runtime, RuntimeError};

/// A sequence state kept between generations so a prompt that extends it
/// forwards only its new tokens.
pub(crate) struct Held<A> {
    pub(crate) state: Qwen4State<A>,
    /// Every token forwarded into `state`, in order.
    pub(crate) ids: Vec<TokenId>,
    pub(crate) mark: Option<Qwen4Mark<A>>,
    pub(crate) reservation: KvCacheId,
}

/// Sequence reuse: off when `capacity` is `None`, else states are sized for
/// `capacity` rows and the last one is kept after each generation.
pub(crate) struct RetainedSequence<A> {
    pub(crate) capacity: Option<u64>,
    pub(crate) held: Option<Held<A>>,
    pub(crate) caches: Option<HeldCaches>,
    /// Qwen4 conversations that left the device; `None` when parking is off.
    pub(crate) parking: Option<Parking>,
}

impl<A> Default for RetainedSequence<A> {
    fn default() -> Self {
        Self {
            capacity: None,
            held: None,
            caches: None,
            parking: None,
        }
    }
}

impl<B: ModelBackend> Runtime<B> {
    /// Keeps the sequence state of each generation for the next one, sized
    /// for `context_rows` tokens: Qwen4 states and DeepSeek KV caches.
    #[must_use]
    pub fn with_sequence_reuse(mut self, context_rows: u64) -> Self {
        self.retained.capacity = Some(context_rows);
        self
    }

    /// Turns sequence reuse on (`Some(rows)`) or off; drops any retained state.
    pub fn set_sequence_reuse(&mut self, context_rows: Option<u64>) -> Result<(), RuntimeError> {
        let dropped = self.drop_retained_sequence();
        self.retained.capacity = context_rows;
        dropped
    }

    /// Releases the retained sequence state, if any, and its reservation, and
    /// drops every parked conversation.
    pub fn drop_retained_sequence(&mut self) -> Result<(), RuntimeError> {
        if let Some(parking) = self.retained.parking.as_mut() {
            parking.clear();
        }
        let caches = match self.retained.caches.take() {
            Some(held) => self.release_held_caches(held),
            None => Ok(()),
        };
        let held = match self.retained.held.take() {
            Some(held) => self.release_held(held),
            None => Ok(()),
        };
        caches.and(held)
    }

    /// Walks prompt tokens through the plan `rows` at a time (at least one).
    #[must_use]
    pub fn with_prompt_chunk(mut self, rows: u64) -> Self {
        self.prompt_chunk = rows.max(1);
        self
    }

    /// Most prompt tokens walked through the plan together.
    #[must_use]
    pub const fn prompt_chunk(&self) -> u64 {
        self.prompt_chunk
    }

    /// `with_prompt_chunk` on a built runtime; drops any retained state,
    /// whose reservation was sized for the previous chunk.
    pub fn set_prompt_chunk(&mut self, rows: u64) -> Result<(), RuntimeError> {
        let dropped = self.drop_retained_sequence();
        self.prompt_chunk = rows.max(1);
        dropped
    }

    /// Test hook: fills the retained state's row-addressed pieces (keys,
    /// values, indexer pools) with NaN bytes so a read of a stale row shows.
    #[doc(hidden)]
    pub fn poison_retained_rows(&mut self) -> Result<(), RuntimeError> {
        let Some(held) = self.retained.held.as_mut() else {
            return Ok(());
        };
        for piece in row_addressed(&mut held.state.layers) {
            let bytes = vec![0xFF_u8; usize::try_from(piece.byte_len()).unwrap_or(usize::MAX)];
            self.device_memory
                .populate_device_allocation_from_host(piece, 0, &bytes)
                .map_err(|error| Site::Stream.err(0, error))?;
        }
        Ok(())
    }

    /// Tokens the retained sequence state holds.
    #[must_use]
    pub fn retained_sequence_tokens(&self) -> u64 {
        self.retained
            .held
            .as_ref()
            .map(|held| held.state.position())
            .or(self.retained.caches.as_ref().map(HeldCaches::tokens))
            .unwrap_or(0)
    }
}

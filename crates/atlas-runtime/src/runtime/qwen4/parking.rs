//! Conversations that left the device for host memory: which one a prompt
//! goes on with, and which ones are dropped to stay within the limit.

use std::collections::VecDeque;
use std::time::Instant;

use atlas_backend::ModelBackend;
use atlas_core::TokenId;

use super::parked::{ParkedConversation, reserve};
use super::retained::Held;
use crate::{ParkingError, Runtime};

/// Where a prompt can go on in a conversation. Recurrent states exist at these
/// two places only, so no other common prefix is of use.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Cut {
    /// After every token it has read.
    Whole(u64),
    /// At its mark, the end of its last prompt.
    Mark(u64),
}

impl Cut {
    pub(crate) const fn tokens(self) -> u64 {
        match self {
            Self::Whole(tokens) | Self::Mark(tokens) => tokens,
        }
    }
}

/// Where `prompt` can go on in a conversation of `ids` marked at `mark`. At least
/// one token must be left to read.
pub(crate) fn usable_cut(ids: &[TokenId], mark: Option<u64>, prompt: &[TokenId]) -> Option<Cut> {
    if ids.len() < prompt.len() && prompt.starts_with(ids) {
        return Some(Cut::Whole(ids.len() as u64));
    }
    let position = mark?;
    let at = usize::try_from(position).ok()?;
    let marked = ids.get(..at)?;
    (at < prompt.len() && prompt.starts_with(marked)).then_some(Cut::Mark(position))
}

/// Conversations of fewer tokens are dropped first and never displace longer ones.
/// Reading so few tokens again is cheap, while even the shortest idle conversation
/// of the released model holds at least 132 MB, so that a client's side requests
/// would otherwise push out the long conversations worth keeping.
pub(super) const LONG_CONVERSATION_TOKENS: usize = 4096;

const fn is_long(tokens: usize) -> bool {
    tokens >= LONG_CONVERSATION_TOKENS
}

/// The parked conversations, at most `limit` bytes of them.
pub(crate) struct Parking {
    limit: u64,
    /// The least recently used first.
    pub(super) parked: VecDeque<ParkedConversation>,
}

impl Parking {
    pub(super) const fn new(limit: u64) -> Self {
        Self {
            limit,
            parked: VecDeque::new(),
        }
    }

    pub(super) fn clear(&mut self) {
        self.parked.clear();
    }

    fn bytes(&self) -> u64 {
        self.parked.iter().map(ParkedConversation::byte_len).sum()
    }

    /// The conversation that `prompt` goes on with the furthest; of equal ones
    /// the most recently used.
    fn best(&self, prompt: &[TokenId]) -> Option<(usize, Cut)> {
        let cuts = self.parked.iter().enumerate().filter_map(|(index, held)| {
            let cut = usable_cut(&held.ids, held.mark, prompt)?;
            Some((index, cut))
        });
        cuts.max_by_key(|(_, cut)| cut.tokens())
    }

    /// Drops conversations until the `needed` bytes of one of `tokens` tokens fit
    /// beside the `returning` ones, which are on their way back to the device but
    /// still in host memory. Short ones go first, then long ones, each the least
    /// recently used first; no long one goes for a short one. Drops nothing when
    /// that cannot make enough room.
    pub(super) fn make_room(
        &mut self,
        tokens: usize,
        needed: u64,
        returning: u64,
    ) -> Result<(), ParkingError> {
        let limit = self.limit;
        let room = returning
            .checked_add(needed)
            .and_then(|taken| limit.checked_sub(taken));
        let Some(room) = room else {
            return Err(ParkingError::OverLimit {
                needed,
                returning,
                limit,
            });
        };
        let long = self.parked.iter().filter(|one| is_long(one.ids.len()));
        let long: u64 = long.map(ParkedConversation::byte_len).sum();
        if !is_long(tokens) && long > room {
            return Err(ParkingError::LongOnesStay {
                needed,
                long,
                limit,
            });
        }
        while self.bytes() > room {
            let short = self.parked.iter().position(|one| !is_long(one.ids.len()));
            let Some(dropped) = self.parked.remove(short.unwrap_or(0)) else {
                break;
            };
            tracing::info!(
                tokens = dropped.ids.len(),
                bytes = dropped.byte_len(),
                "parked conversation dropped for a newer one"
            );
        }
        Ok(())
    }
}

/// A parked conversation taken out to go back to the device.
pub(crate) struct Returning {
    parked: ParkedConversation,
    cut: Cut,
}

impl<B: ModelBackend> Runtime<B> {
    /// Keeps up to `limit_bytes` of idle Qwen4 conversations in host memory, so
    /// that a prompt which goes on with one of them reads only its new tokens;
    /// `None` keeps none. Needs `with_sequence_reuse`; does nothing with the draft
    /// head.
    #[must_use]
    pub fn with_conversation_parking(mut self, limit_bytes: Option<u64>) -> Self {
        self.retained.parking = limit_bytes.map(Parking::new);
        self
    }

    /// Tokens of every parked conversation, the least recently used first.
    #[must_use]
    pub fn parked_conversation_tokens(&self) -> Vec<u64> {
        let parked = self.retained.parking.iter().flat_map(|all| &all.parked);
        parked.map(|one| one.ids.len() as u64).collect()
    }

    /// Host bytes the parked conversations hold.
    #[must_use]
    pub fn parked_conversation_bytes(&self) -> u64 {
        self.retained.parking.as_ref().map_or(0, Parking::bytes)
    }

    /// Finds the conversation `prompt` goes on with. If that is not the live one,
    /// the live one is copied to host memory before anything overwrites it, and a
    /// parked one that is to replace it comes back for `land_returning`.
    pub(crate) fn make_way_for(&mut self, prompt: &[TokenId]) -> Option<Returning> {
        if self.qwen4_draft_enabled() {
            return None;
        }
        let mut parking = self.retained.parking.take()?;
        let returning = self.switch_conversation(&mut parking, prompt);
        self.retained.parking = Some(parking);
        returning
    }

    fn switch_conversation(
        &mut self,
        parking: &mut Parking,
        prompt: &[TokenId],
    ) -> Option<Returning> {
        let live = self.retained.held.as_ref().and_then(|held| {
            let mark = held.mark.as_ref().and_then(|mark| mark.position);
            usable_cut(&held.ids, mark, prompt)
        });
        let live = live.map_or(0, Cut::tokens);
        let best = parking.best(prompt);
        let best = best.filter(|(_, cut)| cut.tokens() > live);
        if best.is_none() && live > 0 {
            return None;
        }
        let returning = best.and_then(|(index, cut)| {
            let parked = parking.parked.remove(index)?;
            Some(Returning { parked, cut })
        });
        // After a failed request there is no live state; the parked one comes back
        // into a new one.
        let Some(mut held) = self.retained.held.take() else {
            return returning;
        };
        if !held.ids.is_empty() {
            let bytes = returning.as_ref().map_or(0, |one| one.parked.byte_len());
            match self.park_live(parking, &mut held, bytes) {
                Ok(()) => {}
                Err(
                    error @ (ParkingError::OverLimit { .. } | ParkingError::LongOnesStay { .. }),
                ) => {
                    tracing::info!(%error, tokens = held.ids.len(), "conversation not parked");
                }
                Err(error) => {
                    let error_chain: &dyn std::error::Error = &error;
                    tracing::warn!(
                        error = error_chain,
                        tokens = held.ids.len(),
                        "conversation could not be parked; its next prompt is read in full"
                    );
                }
            }
        }
        self.retained.held = Some(held);
        returning
    }

    fn park_live(
        &mut self,
        parking: &mut Parking,
        held: &mut Held<B::Allocation>,
        returning: u64,
    ) -> Result<(), ParkingError> {
        let (buffer, needed) = self.parked_bytes_of(held)?;
        parking.make_room(held.ids.len(), needed, returning)?;
        let started = Instant::now();
        let buffer = reserve(buffer)?;
        let reserved = started.elapsed();
        let parked = self.park_conversation(held, buffer)?;
        let copied = started.elapsed().saturating_sub(reserved);
        parking.parked.push_back(parked);
        tracing::info!(
            tokens = held.ids.len(),
            bytes = needed,
            reserve_microseconds = u64::try_from(reserved.as_micros()).unwrap_or(u64::MAX),
            device_copy_microseconds = u64::try_from(copied.as_micros()).unwrap_or(u64::MAX),
            parked = parking.parked.len(),
            parked_bytes = parking.bytes(),
            "conversation parked"
        );
        Ok(())
    }

    /// Copies `returning` into the buffers of `held` and returns the tokens it
    /// brings. When that fails the state is reset, for the prompt to be read in
    /// full; an error means that not even the reset worked.
    pub(crate) fn land_returning(
        &mut self,
        held: &mut Held<B::Allocation>,
        returning: Returning,
    ) -> Result<u64, crate::RuntimeError> {
        let Returning { parked, cut } = returning;
        let (tokens, bytes) = (parked.ids.len(), parked.byte_len());
        let started = Instant::now();
        match self.return_conversation(held, parked, cut) {
            Ok(()) => {
                tracing::info!(
                    tokens = cut.tokens(),
                    parked_tokens = tokens,
                    bytes,
                    device_copy_microseconds =
                        u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX),
                    "conversation returned"
                );
                Ok(cut.tokens())
            }
            Err(error) => {
                let error_chain: &dyn std::error::Error = &error;
                tracing::warn!(
                    error = error_chain,
                    tokens,
                    "conversation could not be returned; its prompt is read in full"
                );
                self.clear_held(held)?;
                Ok(0)
            }
        }
    }
}

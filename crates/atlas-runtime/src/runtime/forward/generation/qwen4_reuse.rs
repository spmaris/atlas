use super::qwen4_sizing::sequence_reuse_bytes_over;
use super::*;
use crate::runtime::qwen4::Held;

pub(super) fn reservation_failure(source: crate::KvCacheStoreError) -> RuntimeError {
    failure(GenerationError::KvGeometry { layer: 0, source })
}

impl<B: ModelBackend> Runtime<B> {
    /// A state of `capacity` rows positioned for `prompt`: the retained one
    /// continued, rewound to its mark or reset, else a new one reserving
    /// `bytes`. Returns it with the number of prompt tokens it already holds.
    pub(super) fn acquire_sequence(
        &mut self,
        prompt: &[TokenId],
        capacity: u64,
        bytes: u64,
    ) -> Result<(Held<B::Allocation>, u64), RuntimeError> {
        if let Some(mut held) = self.retained.held.take() {
            if held.state.context_capacity() == capacity {
                match self.rewind_held(&mut held, prompt) {
                    Ok(reused) => return Ok((held, reused)),
                    Err(error) => {
                        self.release_held(held)?;
                        tracing::warn!(%error, "Qwen4 sequence rewind failed; starting a fresh state");
                    }
                }
            } else {
                self.release_held(held)?;
            }
        }
        let mark_bytes = match self.retained.capacity {
            Some(_) => sequence_reuse_bytes_over(&self.plan, self.qwen4_draft_enabled())
                .map_err(failure)?,
            None => 0,
        };
        let total =
            bytes
                .checked_add(mark_bytes)
                .ok_or(failure(GenerationError::AccountingOverflow {
                    quantity: "state rows",
                }))?;
        let reservation = self.reserve_state_bytes(total).map_err(failure)?;
        let created = self.new_qwen4_state(capacity).and_then(|mut state| {
            if self.retained.capacity.is_none() {
                return Ok((state, None));
            }
            match self.new_qwen4_mark(&mut state) {
                Ok(mark) => Ok((state, Some(mark))),
                Err(error) => {
                    let _ = self.release_qwen4_state(state);
                    Err(error)
                }
            }
        });
        match created {
            Ok((state, mark)) => Ok((
                Held {
                    state,
                    ids: Vec::new(),
                    mark,
                    reservation,
                },
                0,
            )),
            Err(primary) => {
                let cancelled = self.kv_cache_store.cancel_reservation(reservation);
                Err(failure(GenerationError::StateCreation {
                    primary: Box::new(primary),
                    cleanup: cancelled
                        .err()
                        .map(|source| Box::new(reservation_failure(source))),
                }))
            }
        }
    }

    fn rewind_held(
        &mut self,
        held: &mut Held<B::Allocation>,
        prompt: &[TokenId],
    ) -> Result<u64, RuntimeError> {
        let live = held.ids.len();
        if live < prompt.len() && prompt.starts_with(&held.ids) {
            return u64::try_from(live).map_err(|_| RuntimeError::ForwardContract);
        }
        let marked = held.mark.as_ref().and_then(|mark| mark.position);
        if let Some(position) = marked
            && let Ok(at) = usize::try_from(position)
            && at < prompt.len()
            && at <= live
            && held.ids[..at] == prompt[..at]
            && let Some(mark) = held.mark.as_ref()
        {
            self.restore_qwen4_mark(&mut held.state, mark)?;
            held.ids.truncate(at);
            return Ok(position);
        }
        self.reset_qwen4_state(&mut held.state)?;
        held.ids.clear();
        if let Some(mark) = held.mark.as_mut() {
            mark.position = None;
        }
        Ok(0)
    }

    /// Releases a sequence state, its mark and its reservation.
    pub(crate) fn release_held(&mut self, held: Held<B::Allocation>) -> Result<(), RuntimeError> {
        let Held {
            state,
            mark,
            reservation,
            ..
        } = held;
        let mut first = self.release_qwen4_state(state);
        if let Some(mark) = mark {
            let released = self.release_qwen4_mark(mark);
            if first.is_ok() {
                first = released;
            }
        }
        if let Err(source) = self.kv_cache_store.cancel_reservation(reservation)
            && first.is_ok()
        {
            first = Err(reservation_failure(source));
        }
        first
    }
}

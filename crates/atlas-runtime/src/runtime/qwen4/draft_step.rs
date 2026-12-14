//! Decode rows for drafting: every row's logits with its trunk streams kept,
//! and the draft head's top token alone.

use atlas_backend::{GreedyPick, ModelBackend};
use atlas_core::{TokenId, TokenPosition};

use super::draft::{Qwen4Hidden, draft_top1, hidden_rows};
use super::gather::Picked;
use super::row::Row;
use super::split::Qwen4Split;
use super::state::Qwen4State;
use crate::{Runtime, RuntimeError, TokenExecution};

/// Each row's logits and kept trunk streams.
pub type KeptLogits<A> = (Vec<Vec<f32>>, Vec<Qwen4Hidden<A>>);

impl<B: ModelBackend> Runtime<B> {
    /// Consecutive tokens at the state's next positions in one walk, returning
    /// each row's logits and trunk streams. With `split`, the in-place pieces
    /// as they stood after each row but the last are copied to its slots, so
    /// the rows after any of them can be undone with `undo_qwen4_split_rows`.
    pub(crate) fn run_qwen4_rows_logits_kept(
        &mut self,
        tokens: &[TokenId],
        state: &mut Qwen4State<B::Allocation>,
        measured: &mut TokenExecution,
        split: Option<&mut Qwen4Split<B::Allocation>>,
    ) -> Result<KeptLogits<B::Allocation>, RuntimeError> {
        let position = TokenPosition::new(state.position);
        let (picked, kept) = self.qwen4_walk_kept(
            tokens,
            position,
            state,
            measured,
            (None, false, true),
            split,
        )?;
        match picked {
            Picked::Logits(logits)
                if logits.len() == tokens.len() && kept.len() == tokens.len() =>
            {
                Ok((logits, hidden_rows(kept)))
            }
            _ => {
                for streams in kept {
                    state.scratch.put(streams);
                }
                Err(RuntimeError::ForwardContract)
            }
        }
    }

    /// `run_qwen4_draft_rows`, returning only the head's top token after the
    /// last row, picked on the device where the head allows; `None` when the
    /// logits are not finite.
    pub fn run_qwen4_draft_pick(
        &mut self,
        rows: Vec<(Qwen4Hidden<B::Allocation>, TokenId)>,
        state: &mut Qwen4State<B::Allocation>,
    ) -> Result<Option<TokenId>, RuntimeError> {
        let at = state.draft_position.unwrap_or(0);
        let mut walked = Vec::with_capacity(rows.len());
        for (offset, (hidden, token)) in (at..).zip(rows) {
            let mut row = Row::new(token, offset, 0);
            row.kept = Some(hidden.streams);
            row.logits = false;
            walked.push(row);
        }
        let result = self.qwen4_draft_walk(&mut walked, state, true);
        for row in walked {
            row.release_into(&mut state.scratch);
        }
        Ok(match result? {
            Picked::Picks(picks) => match picks.last() {
                Some(GreedyPick::Token(token)) => Some(TokenId::new(*token)),
                Some(GreedyPick::NonFinite { .. }) => None,
                None => return Err(RuntimeError::ForwardContract),
            },
            Picked::Logits(mut logits) => {
                let last = logits.pop().ok_or(RuntimeError::ForwardContract)?;
                draft_top1(&last).map(|(token, _)| token)
            }
        })
    }
}

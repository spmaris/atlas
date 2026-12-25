//! Decode rows for drafting: every row's logits with its trunk streams kept,
//! and the draft head's top token alone.

use atlas_backend::{GreedyPick, ModelBackend};
use atlas_core::{TokenId, TokenPosition};

use super::draft::{Qwen4Hidden, draft_top1, hidden_rows};
use super::gather::{Pick, Picked};
use super::row::Row;
use super::split::Qwen4Split;
use super::state::Qwen4State;
use super::streams::StreamWants;
use crate::{Runtime, RuntimeError, TokenExecution};

/// Each row's logits and kept trunk streams.
pub type KeptLogits<A> = (Vec<Vec<f32>>, Vec<Qwen4Hidden<A>>);

/// The draft head's top token with its probability, and the last row's head
/// streams when kept.
pub type DraftTop<A> = (Option<(TokenId, f32)>, Option<Qwen4Hidden<A>>);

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
        let mut split = split;
        if let Some(split) = split.as_deref_mut() {
            self.save_split_tails(state, split, tokens.len())?;
        }
        let position = TokenPosition::new(state.position);
        let (picked, kept) = self.qwen4_walk_kept(
            tokens,
            position,
            state,
            measured,
            (None, Pick::Logits, true),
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
    /// last row, picked on the device; `None` when the logits are not finite.
    pub fn run_qwen4_draft_pick(
        &mut self,
        rows: Vec<(Qwen4Hidden<B::Allocation>, TokenId)>,
        state: &mut Qwen4State<B::Allocation>,
    ) -> Result<Option<TokenId>, RuntimeError> {
        let (top, _) = self.run_qwen4_draft_top(rows, state, (false, false))?;
        Ok(top.map(|(token, _)| token))
    }

    /// The draft head on `rows`: its top token after the last row, with that
    /// token's probability when `probability` (1 otherwise), both picked on the
    /// device where the head allows, and with `keep` the last
    /// row's streams entering the head's collapse, which a further head call
    /// may read as the trunk streams of the row after it. The top token is
    /// `None` when the logits are not finite.
    pub fn run_qwen4_draft_top(
        &mut self,
        rows: Vec<(Qwen4Hidden<B::Allocation>, TokenId)>,
        state: &mut Qwen4State<B::Allocation>,
        (probability, keep): (bool, bool),
    ) -> Result<DraftTop<B::Allocation>, RuntimeError> {
        let at = state.draft_position.unwrap_or(0);
        let mut walked = Vec::with_capacity(rows.len());
        for (offset, (hidden, token)) in (at..).zip(rows) {
            let mut row = Row::new(token, offset, 0);
            row.kept = Some(hidden.streams);
            row.wants = StreamWants::Nothing;
            walked.push(row);
        }
        if let Some(last) = walked.last_mut() {
            last.keep = keep;
        }
        let result = self.qwen4_draft_walk(&mut walked, state, Pick::Greedy);
        // With `keep` the collapse left the last row's head streams in `kept`.
        let streams = match (&result, keep) {
            (Ok(_), true) => walked.last_mut().and_then(|row| row.kept.take()),
            _ => None,
        };
        for row in walked {
            row.release_into(&mut state.scratch);
        }
        let top = match result {
            Ok(Picked::Picks(picks)) => match picks.last() {
                Some((GreedyPick::Token(token), _)) => Ok(Some((TokenId::new(*token), 1.0))),
                Some((GreedyPick::NonFinite { .. }, _)) => Ok(None),
                None => Err(RuntimeError::ForwardContract),
            },
            Ok(Picked::Tops(tops)) => match tops.last() {
                Some((GreedyPick::Token(token), p)) => Ok(Some((
                    TokenId::new(*token),
                    if probability { *p } else { 1.0 },
                ))),
                Some((GreedyPick::NonFinite { .. }, _)) => Ok(None),
                None => Err(RuntimeError::ForwardContract),
            },
            Ok(Picked::Logits(mut logits)) => match logits.pop() {
                Some(last) if probability => Ok(draft_top1(&last)),
                Some(last) => Ok(draft_top1(&last).map(|(token, _)| (token, 1.0))),
                None => Err(RuntimeError::ForwardContract),
            },
            Ok(Picked::Each(_)) => Err(RuntimeError::ForwardContract),
            Err(error) => Err(error),
        };
        match (top, streams) {
            (Ok(top), streams) => Ok((top, streams.map(|streams| Qwen4Hidden { streams }))),
            (Err(error), streams) => {
                if let Some(streams) = streams {
                    state.scratch.put(streams);
                }
                Err(error)
            }
        }
    }
}

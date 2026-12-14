//! The state a walk of several rows leaves after each row but the last, so
//! the rows after any of them can be undone: recurrent and convolution states
//! and n-gram histories. Row-addressed pieces need nothing: rows past the
//! position are written again before they are read.

use atlas_backend::{DeviceAllocation, ModelBackend};
use atlas_core::{ExecutionContext, ExecutionTraceId, TokenId, TokenPosition};

use super::kernels::{Site, view, view_mut};
use super::split_tail::SplitTail;
use super::state::{LayerState, Qwen4State};
use crate::{Runtime, RuntimeError, TokenExecution};

/// Per operation and slot `k`, copies of that operation's in-place pieces as
/// they stood after row `k` of the last split walk.
pub struct Qwen4Split<A> {
    pub(super) pieces: Vec<Vec<Vec<A>>>,
    /// Per operation, its indexer tail as it stood before the last walk.
    pub(super) tails: Vec<Option<SplitTail<A>>>,
    /// The rows of the last walk.
    pub(super) walked: usize,
}

/// The pieces of one layer a row updates in place.
pub(super) fn in_place<A>(layer: &mut LayerState<A>) -> Vec<&mut A> {
    match layer {
        LayerState::TokenMix { conv, recurrent } => vec![conv, recurrent],
        LayerState::Ngram { history, .. } => vec![history],
        _ => Vec::new(),
    }
}

/// Copies `pieces` into `copies`, piece by piece.
pub(super) fn copy_pieces<B: ModelBackend>(
    memory: &mut B,
    pieces: Vec<&mut B::Allocation>,
    copies: &mut [B::Allocation],
) -> Result<(), RuntimeError> {
    if pieces.len() != copies.len() {
        return Err(RuntimeError::ForwardContract);
    }
    for (piece, copy) in pieces.into_iter().zip(copies) {
        let source = view(Site::Stream, 0, &*piece)?;
        let destination = view_mut(Site::Stream, 0, copy)?;
        memory
            .execute_device_copy(source, destination)
            .map_err(|error| Site::Stream.err(0, error))?;
    }
    Ok(())
}

/// After row `number` of a walk of `rows` rows, copies the n-gram history of
/// operation `index` into slot `number` of `split`; the last row needs none.
pub(super) fn snap_ngram<B: ModelBackend>(
    memory: &mut B,
    layers: &mut [LayerState<B::Allocation>],
    split: Option<&mut [Vec<Vec<B::Allocation>>]>,
    index: usize,
    (number, rows): (usize, usize),
) -> Result<(), RuntimeError> {
    let Some(split) = split.filter(|_| number + 1 < rows) else {
        return Ok(());
    };
    let layer = layers.get_mut(index).ok_or(RuntimeError::ForwardContract)?;
    let copies = split
        .get_mut(index)
        .and_then(|slots| slots.get_mut(number))
        .ok_or(RuntimeError::ForwardContract)?;
    copy_pieces(memory, in_place(layer), copies)
}

impl<B: ModelBackend> Runtime<B> {
    /// Allocates `slots` copies shaped like `state`'s in-place pieces, enough
    /// for a split walk of `slots + 1` rows.
    #[doc(hidden)]
    pub fn new_qwen4_split(
        &mut self,
        state: &mut Qwen4State<B::Allocation>,
        slots: usize,
    ) -> Result<Qwen4Split<B::Allocation>, RuntimeError> {
        let sizes: Vec<Vec<u64>> = state
            .layers
            .iter_mut()
            .map(|layer| {
                in_place(layer)
                    .iter()
                    .map(|piece| piece.byte_len())
                    .collect()
            })
            .collect();
        let tails = self.new_split_tails(state)?;
        let mut split = Qwen4Split {
            pieces: Vec::with_capacity(sizes.len()),
            tails,
            walked: 0,
        };
        for layer in sizes {
            split.pieces.push(Vec::with_capacity(slots));
            for _ in 0..slots {
                let mut copies = Vec::with_capacity(layer.len());
                for &bytes in &layer {
                    match self.device_memory.allocate_device_bytes(bytes) {
                        Ok(copy) => copies.push(copy),
                        Err(error) => {
                            split.pieces.push(vec![copies]);
                            let _ = self.release_qwen4_split(split);
                            return Err(Site::Stream.err(0, error));
                        }
                    }
                }
                if let Some(slots) = split.pieces.last_mut() {
                    slots.push(copies);
                }
            }
        }
        Ok(split)
    }

    #[doc(hidden)]
    pub fn release_qwen4_split(
        &mut self,
        split: Qwen4Split<B::Allocation>,
    ) -> Result<(), RuntimeError> {
        let mut first = self.release_split_tails(split.tails);
        for mut copy in split.pieces.into_iter().flatten().flatten() {
            if let Err(error) = self.device_memory.release_device_allocation(&mut copy)
                && first.is_ok()
            {
                first = Err(Site::Stream.err(0, error));
            }
        }
        first
    }

    /// Consecutive tokens at the state's next positions in one split walk,
    /// returning each row's logits; for tests of `undo_qwen4_split_rows`.
    #[doc(hidden)]
    pub fn run_qwen4_split_rows(
        &mut self,
        tokens: &[TokenId],
        state: &mut Qwen4State<B::Allocation>,
        split: &mut Qwen4Split<B::Allocation>,
    ) -> Result<Vec<Vec<f32>>, RuntimeError> {
        let first = tokens.first().ok_or(RuntimeError::ForwardContract)?;
        let at = TokenPosition::new(state.position);
        let context = ExecutionContext::new(ExecutionTraceId::new(0), *first, at);
        let mut measured = TokenExecution::new(context);
        let (logits, kept) =
            self.run_qwen4_rows_logits_kept(tokens, state, &mut measured, Some(split))?;
        for hidden in kept {
            state.recycle_hidden(hidden);
        }
        Ok(logits)
    }

    /// Undoes the last `dropped` rows of the split walk that left `state` where
    /// it is, whose first `kept` rows stay: the in-place pieces as they stood
    /// after row `kept - 1`, `dropped` n-gram ids fewer and the position
    /// `dropped` rows back, and the indexer tail slots those rows wrote as
    /// they stood before the walk. Checks everything before changing anything.
    #[doc(hidden)]
    pub fn undo_qwen4_split_rows(
        &mut self,
        state: &mut Qwen4State<B::Allocation>,
        split: &mut Qwen4Split<B::Allocation>,
        kept: usize,
        dropped: usize,
    ) -> Result<(), RuntimeError> {
        let back = u64::try_from(dropped).map_err(|_| RuntimeError::ForwardContract)?;
        let slot = kept.checked_sub(1).ok_or(RuntimeError::ForwardContract)?;
        let fits = split.pieces.len() == state.layers.len()
            && dropped > 0
            && back <= state.position
            && state
                .layers
                .iter_mut()
                .zip(&split.pieces)
                .all(|(layer, slots)| {
                    let ids = match layer {
                        LayerState::Ngram { ids, .. } => ids.len() >= dropped,
                        _ => true,
                    };
                    ids && slots
                        .get(slot)
                        .is_some_and(|copies| copies.len() == in_place(layer).len())
                });
        if !fits || !Self::split_tails_fit(state, split) {
            return Err(RuntimeError::ForwardContract);
        }
        self.restore_split_tails(state, split, (state.position, back))?;
        for (layer, slots) in state.layers.iter_mut().zip(&split.pieces) {
            let copies = slots.get(slot).ok_or(RuntimeError::ForwardContract)?;
            for (piece, copy) in in_place(layer).into_iter().zip(copies) {
                let source = view(Site::Stream, 0, copy)?;
                let destination = view_mut(Site::Stream, 0, piece)?;
                self.device_memory
                    .execute_device_copy(source, destination)
                    .map_err(|error| Site::Stream.err(0, error))?;
            }
            if let LayerState::Ngram { ids, .. } = layer {
                ids.truncate(ids.len() - dropped);
            }
        }
        state.position -= back;
        Ok(())
    }
}

impl<A> Qwen4State<A> {
    /// Points the draft head at row `at`, never past the trunk's position.
    pub(crate) fn seat_draft(&mut self, at: u64) {
        if let Some(draft) = self.draft_position.as_mut() {
            *draft = at.min(self.position);
        }
    }
}

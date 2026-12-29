use atlas_backend::{DeviceAllocation, ModelBackend};

use super::kernels::{Site, view, view_mut};
use super::state::{LayerState, Qwen4State};
use crate::{Runtime, RuntimeError};

/// Copies of the fixed-size state pieces (recurrent and convolution states,
/// indexer tails, n-gram histories) taken at `position`. Row-addressed pieces
/// need no copy: rows past the mark are written again before they are read.
pub struct Qwen4Mark<A> {
    pub(crate) position: Option<u64>,
    draft_position: Option<u64>,
    pub(super) copies: Vec<A>,
}

impl<A> Qwen4Mark<A> {
    pub(crate) fn into_allocations(self) -> Vec<A> {
        self.copies
    }
}

/// The pieces of one size however long the sequence.
pub(super) fn fixed<A: DeviceAllocation>(layers: &mut [LayerState<A>]) -> Vec<&mut A> {
    let mut pieces = Vec::new();
    for layer in layers {
        match layer {
            LayerState::TokenMix { conv, recurrent } => {
                pieces.push(conv);
                pieces.push(recurrent);
            }
            LayerState::Attention { index, .. } => pieces.extend(index.first_mut()),
            LayerState::Ngram { history, .. } => pieces.push(history),
            LayerState::None => {}
        }
    }
    pieces.retain(|piece| piece.byte_len() > 0);
    pieces
}

/// The row-addressed pieces: keys, values and the indexer pools past the tail.
pub(super) fn row_addressed<A>(layers: &mut [LayerState<A>]) -> Vec<&mut A> {
    let mut pieces = Vec::new();
    for layer in layers {
        if let LayerState::Attention {
            keys,
            values,
            index,
            ..
        } = layer
        {
            pieces.push(keys);
            pieces.push(values);
            pieces.extend(index.iter_mut().skip(1));
        }
    }
    pieces
}

fn rewind<A>(state: &mut Qwen4State<A>, position: u64) -> Result<(), RuntimeError> {
    let dropped = match state.position.checked_sub(position) {
        Some(value) => usize::try_from(value).map_err(|_| RuntimeError::ForwardContract)?,
        None => return Err(RuntimeError::ForwardContract),
    };
    for layer in &mut state.layers {
        if let LayerState::Ngram { ids, .. } = layer {
            let kept = ids
                .len()
                .checked_sub(dropped)
                .ok_or(RuntimeError::ForwardContract)?;
            ids.truncate(kept);
        }
    }
    state.position = position;
    Ok(())
}

impl<B: ModelBackend> Runtime<B> {
    /// Allocates an empty mark shaped like `state`'s fixed pieces.
    pub(crate) fn new_qwen4_mark(
        &mut self,
        state: &mut Qwen4State<B::Allocation>,
    ) -> Result<Qwen4Mark<B::Allocation>, RuntimeError> {
        let sizes: Vec<u64> = fixed(&mut state.layers)
            .iter()
            .map(|piece| piece.byte_len())
            .collect();
        let mut mark = Qwen4Mark {
            position: None,
            draft_position: None,
            copies: Vec::with_capacity(sizes.len()),
        };
        for bytes in sizes {
            match self.device_memory.allocate_device_bytes(bytes) {
                Ok(copy) => mark.copies.push(copy),
                Err(error) => {
                    let _ = self.release_qwen4_mark(mark);
                    return Err(Site::Stream.err(0, error));
                }
            }
        }
        Ok(mark)
    }

    pub(crate) fn release_qwen4_mark(
        &mut self,
        mark: Qwen4Mark<B::Allocation>,
    ) -> Result<(), RuntimeError> {
        let mut first = Ok(());
        for mut copy in mark.into_allocations() {
            if let Err(error) = self.device_memory.release_device_allocation(&mut copy)
                && first.is_ok()
            {
                first = Err(Site::Stream.err(0, error));
            }
        }
        first
    }

    /// Records the fixed pieces of `state` at its current position.
    pub(crate) fn take_qwen4_mark(
        &mut self,
        state: &mut Qwen4State<B::Allocation>,
        mark: &mut Qwen4Mark<B::Allocation>,
    ) -> Result<(), RuntimeError> {
        mark.position = None;
        let pieces = fixed(&mut state.layers);
        if pieces.len() != mark.copies.len() {
            return Err(RuntimeError::ForwardContract);
        }
        for (piece, copy) in pieces.into_iter().zip(&mut mark.copies) {
            let source = view(Site::Stream, 0, &*piece)?;
            let destination = view_mut(Site::Stream, 0, copy)?;
            self.device_memory
                .execute_device_copy(source, destination)
                .map_err(|error| Site::Stream.err(0, error))?;
        }
        mark.position = Some(state.position);
        mark.draft_position = state.draft_position;
        Ok(())
    }

    /// Puts `state` back to the position and fixed pieces `mark` recorded.
    pub(crate) fn restore_qwen4_mark(
        &mut self,
        state: &mut Qwen4State<B::Allocation>,
        mark: &Qwen4Mark<B::Allocation>,
    ) -> Result<(), RuntimeError> {
        let position = mark.position.ok_or(RuntimeError::ForwardContract)?;
        let pieces = fixed(&mut state.layers);
        if pieces.len() != mark.copies.len() {
            return Err(RuntimeError::ForwardContract);
        }
        for (piece, copy) in pieces.into_iter().zip(&mark.copies) {
            let source = view(Site::Stream, 0, copy)?;
            let destination = view_mut(Site::Stream, 0, piece)?;
            self.device_memory
                .execute_device_copy(source, destination)
                .map_err(|error| Site::Stream.err(0, error))?;
        }
        if state.draft_position.is_some() != mark.draft_position.is_some() {
            return Err(RuntimeError::ForwardContract);
        }
        state.draft_position = mark.draft_position;
        rewind(state, position)
    }

    /// Returns `state` to position zero as a fresh state would be.
    pub(crate) fn reset_qwen4_state(
        &mut self,
        state: &mut Qwen4State<B::Allocation>,
    ) -> Result<(), RuntimeError> {
        for piece in fixed(&mut state.layers) {
            let zeros = vec![0_u8; usize::try_from(piece.byte_len()).unwrap_or(usize::MAX)];
            self.device_memory
                .populate_device_allocation_from_host(piece, 0, &zeros)
                .map_err(|error| Site::Stream.err(0, error))?;
        }
        state.draft_position = state.draft_position.map(|_| 0);
        rewind(state, 0)
    }
}

//! The state a two-row walk leaves after its first row, so the second row
//! can be undone: recurrent and convolution states and n-gram histories.
//! Row-addressed pieces need nothing: rows past the position are written again
//! before they are read.

use atlas_backend::{DeviceAllocation, ModelBackend};

use super::kernels::{Site, view, view_mut};
use super::state::{LayerState, Qwen4State};
use crate::{Runtime, RuntimeError};

/// Per operation, copies of that operation's in-place pieces as they stood
/// after the first row of the last split walk.
pub struct Qwen4Split<A> {
    pub(super) pieces: Vec<Vec<A>>,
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

impl<B: ModelBackend> Runtime<B> {
    /// Allocates copies shaped like `state`'s in-place pieces.
    pub(crate) fn new_qwen4_split(
        &mut self,
        state: &mut Qwen4State<B::Allocation>,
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
        let mut split = Qwen4Split {
            pieces: Vec::with_capacity(sizes.len()),
        };
        for layer in sizes {
            let mut copies = Vec::with_capacity(layer.len());
            for bytes in layer {
                match self.device_memory.allocate_device_bytes(bytes) {
                    Ok(copy) => copies.push(copy),
                    Err(error) => {
                        split.pieces.push(copies);
                        let _ = self.release_qwen4_split(split);
                        return Err(Site::Stream.err(0, error));
                    }
                }
            }
            split.pieces.push(copies);
        }
        Ok(split)
    }

    pub(crate) fn release_qwen4_split(
        &mut self,
        split: Qwen4Split<B::Allocation>,
    ) -> Result<(), RuntimeError> {
        let mut first = Ok(());
        for mut copy in split.pieces.into_iter().flatten() {
            if let Err(error) = self.device_memory.release_device_allocation(&mut copy)
                && first.is_ok()
            {
                first = Err(Site::Stream.err(0, error));
            }
        }
        first
    }

    /// Undoes the last row of the split walk that left `state` where it is:
    /// the in-place pieces as they stood after its first row, one n-gram id
    /// fewer and the position one row back.
    pub(crate) fn undo_qwen4_split_row(
        &mut self,
        state: &mut Qwen4State<B::Allocation>,
        split: &mut Qwen4Split<B::Allocation>,
    ) -> Result<(), RuntimeError> {
        if split.pieces.len() != state.layers.len() || state.position == 0 {
            return Err(RuntimeError::ForwardContract);
        }
        for (layer, copies) in state.layers.iter_mut().zip(&split.pieces) {
            let pieces = in_place(layer);
            if pieces.len() != copies.len() {
                return Err(RuntimeError::ForwardContract);
            }
            for (piece, copy) in pieces.into_iter().zip(copies) {
                let source = view(Site::Stream, 0, copy)?;
                let destination = view_mut(Site::Stream, 0, piece)?;
                self.device_memory
                    .execute_device_copy(source, destination)
                    .map_err(|error| Site::Stream.err(0, error))?;
            }
            if let LayerState::Ngram { ids, .. } = layer
                && ids.pop().is_none()
            {
                return Err(RuntimeError::ForwardContract);
            }
        }
        state.position -= 1;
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

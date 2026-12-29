//! A conversation's state as host bytes: copied off the device at its used
//! length, not at the length the device buffers have room for.

use atlas_backend::{
    DeviceAllocation, DeviceAllocationView, DeviceMemoryBackend, HostCopyBackend, ModelBackend,
};
use atlas_core::{AttentionPlan, ModelPlan, TokenId};

use super::mark::fixed;
use super::parking::Cut;
use super::retained::Held;
use super::state::LayerState;
use crate::{ParkingError, Runtime};

/// Everything a conversation needs to go on: `bytes` holds the fixed-size
/// pieces, the mark's copies of them if `mark` is set, then the filled rows.
pub(crate) struct ParkedConversation {
    pub(super) ids: Vec<TokenId>,
    pub(super) mark: Option<u64>,
    pub(super) ngram_ids: Vec<Vec<u32>>,
    pub(super) bytes: Vec<u8>,
}

impl ParkedConversation {
    pub(super) fn byte_len(&self) -> u64 {
        self.bytes.len() as u64 + host_side_bytes(self.ids.len(), self.ngram_ids.len())
    }
}

/// Host bytes of the token ids, and of their copy in each n-gram layer.
fn host_side_bytes(tokens: usize, ngram_layers: usize) -> u64 {
    tokens as u64 * (size_of::<TokenId>() + ngram_layers * size_of::<u32>()) as u64
}

/// The row-addressed pieces that later tokens read, each with the bytes the
/// first `rows` rows fill. Group scores are left out: they are written anew
/// before every read.
fn filled<'a, A: DeviceAllocation>(
    plan: &ModelPlan,
    layers: &'a mut [LayerState<A>],
    rows: u64,
) -> Result<Vec<(&'a mut A, u64)>, ParkingError> {
    let precision = plan.activation_precision();
    if plan.operations().len() != layers.len() {
        return Err(ParkingError::Shape);
    }
    let mut pieces = Vec::new();
    for (operation, layer) in plan.operations().iter().zip(layers) {
        let LayerState::Attention {
            keys,
            values,
            index,
            ..
        } = layer
        else {
            continue;
        };
        let Some(AttentionPlan::Grouped(attention)) = operation.attention() else {
            return Err(ParkingError::Shape);
        };
        let used = attention
            .cache_row_bytes(precision)
            .and_then(|row| row.checked_mul(rows))
            .ok_or(ParkingError::Shape)?;
        pieces.push((keys, used));
        pieces.push((values, used));
        if let Some(indexer) = attention.indexer() {
            // The pooled keys of the complete groups only.
            let ratio = u64::from(indexer.ratio.max(1));
            let [_, used, _] = indexer
                .state_bytes(rows / ratio * ratio, precision)
                .ok_or(ParkingError::Shape)?;
            let pooled = index.get_mut(1).ok_or(ParkingError::Shape)?;
            pieces.push((pooled, used));
        }
    }
    match pieces.iter().all(|(piece, used)| *used <= piece.byte_len()) {
        true => Ok(pieces),
        false => Err(ParkingError::Shape),
    }
}

/// The next `length` bytes of a parked copy that is read piece by piece.
fn next<'b>(bytes: &'b [u8], at: &mut usize, length: u64) -> Result<&'b [u8], ParkingError> {
    let length = usize::try_from(length).map_err(|_| ParkingError::Shape)?;
    let end = at.checked_add(length).ok_or(ParkingError::Shape)?;
    let part = bytes.get(*at..end).ok_or(ParkingError::Shape)?;
    *at = end;
    Ok(part)
}

/// Host bytes, all of them reserved and touched before anything is copied.
pub(super) fn reserve(bytes: u64) -> Result<Vec<u8>, ParkingError> {
    let length = usize::try_from(bytes).map_err(|_| ParkingError::Shape)?;
    let mut buffer = Vec::new();
    match buffer.try_reserve_exact(length) {
        Ok(()) => buffer.resize(length, 0),
        Err(source) => return Err(ParkingError::HostMemory { bytes, source }),
    }
    Ok(buffer)
}

fn copy_out<B: HostCopyBackend>(
    memory: &mut B,
    piece: &B::Allocation,
    into: &mut &mut [u8],
    bytes: u64,
) -> Result<(), ParkingError> {
    if bytes == 0 {
        return Ok(());
    }
    let length = usize::try_from(bytes).map_err(|_| ParkingError::Shape)?;
    let Some((part, rest)) = std::mem::take(into).split_at_mut_checked(length) else {
        return Err(ParkingError::Shape);
    };
    *into = rest;
    let source = DeviceAllocationView::new(piece, 0, bytes).map_err(ParkingError::Copy)?;
    memory
        .copy_device_bytes_to_host(source, part)
        .map_err(ParkingError::Copy)
}

fn copy_in<B: DeviceMemoryBackend>(
    memory: &mut B,
    piece: &mut B::Allocation,
    bytes: &[u8],
) -> Result<(), ParkingError> {
    memory
        .populate_device_allocation_from_host(piece, 0, bytes)
        .map_err(ParkingError::Copy)
}

impl<B: ModelBackend> Runtime<B> {
    /// Bytes of the buffer `park_conversation` fills for `held`, and the bytes
    /// the parked conversation counts in all.
    pub(super) fn parked_bytes_of(
        &self,
        held: &mut Held<B::Allocation>,
    ) -> Result<(u64, u64), ParkingError> {
        let rows = held.state.position();
        if usize::try_from(rows).ok() != Some(held.ids.len()) {
            return Err(ParkingError::Shape);
        }
        let layers = &mut held.state.layers;
        let copies = match held.mark.as_ref().and_then(|mark| mark.position) {
            Some(_) => 2,
            None => 1,
        };
        let pieces: u64 = fixed(layers).iter().map(|piece| piece.byte_len()).sum();
        let rows: u64 = filled(&self.plan, layers, rows)?
            .iter()
            .map(|(_, used)| used)
            .sum();
        let buffer = pieces * copies + rows;
        let ngram_layers = layers
            .iter()
            .filter(|layer| matches!(layer, LayerState::Ngram { .. }))
            .count();
        Ok((
            buffer,
            buffer + host_side_bytes(held.ids.len(), ngram_layers),
        ))
    }

    /// Copies `held` into `buffer`, which has the length `parked_bytes_of` gave.
    /// The device state is only read, and stays usable whatever happens.
    pub(super) fn park_conversation(
        &mut self,
        held: &mut Held<B::Allocation>,
        mut buffer: Vec<u8>,
    ) -> Result<ParkedConversation, ParkingError> {
        let memory = &mut self.device_memory;
        memory.wait().map_err(ParkingError::Copy)?;
        let rows = held.state.position();
        let layers = &mut held.state.layers;
        let mut into = buffer.as_mut_slice();
        for piece in fixed(layers) {
            let bytes = piece.byte_len();
            copy_out(memory, piece, &mut into, bytes)?;
        }
        let mark = held.mark.as_ref().filter(|mark| mark.position.is_some());
        for copy in mark.map(|mark| mark.copies.as_slice()).unwrap_or_default() {
            copy_out(memory, copy, &mut into, copy.byte_len())?;
        }
        for (piece, used) in filled(&self.plan, layers, rows)? {
            copy_out(memory, piece, &mut into, used)?;
        }
        if !into.is_empty() {
            return Err(ParkingError::Shape);
        }
        let ngram_ids = layers.iter().filter_map(|layer| match layer {
            LayerState::Ngram { ids, .. } => Some(ids.clone()),
            _ => None,
        });
        Ok(ParkedConversation {
            ids: held.ids.clone(),
            mark: mark.and_then(|mark| mark.position),
            ngram_ids: ngram_ids.collect(),
            bytes: buffer,
        })
    }

    /// Puts `parked` into the device buffers of `held`, up to `cut`, whatever
    /// they held before. After an error the state must be reset or discarded;
    /// its token history is then still that of the conversation it held.
    pub(super) fn return_conversation(
        &mut self,
        held: &mut Held<B::Allocation>,
        parked: ParkedConversation,
        cut: Cut,
    ) -> Result<(), ParkingError> {
        let rows = parked.ids.len() as u64;
        if rows > held.state.context_capacity() || cut.tokens() > rows {
            return Err(ParkingError::Shape);
        }
        let memory = &mut self.device_memory;
        let layers = &mut held.state.layers;
        let mut at = 0;
        for piece in fixed(layers) {
            let bytes = next(&parked.bytes, &mut at, piece.byte_len())?;
            // At the mark these come from the mark's copies instead.
            if matches!(cut, Cut::Whole(_)) {
                copy_in(memory, piece, bytes)?;
            }
        }
        match (held.mark.as_mut(), parked.mark) {
            (Some(mark), Some(_)) => {
                for copy in &mut mark.copies {
                    let bytes = next(&parked.bytes, &mut at, copy.byte_len())?;
                    copy_in(memory, copy, bytes)?;
                }
            }
            (None, Some(_)) => return Err(ParkingError::Shape),
            (_, None) => {}
        }
        let wanted: Vec<u64> = filled(&self.plan, layers, cut.tokens())?
            .iter()
            .map(|(_, used)| *used)
            .collect();
        for ((piece, used), wanted) in filled(&self.plan, layers, rows)?.into_iter().zip(wanted) {
            let bytes = next(&parked.bytes, &mut at, used)?;
            let bytes = next(bytes, &mut 0, wanted)?;
            copy_in(memory, piece, bytes)?;
        }
        memory.wait().map_err(ParkingError::Copy)?;

        let ngram = layers.iter_mut().filter_map(|layer| match layer {
            LayerState::Ngram { ids, .. } => Some(ids),
            _ => None,
        });
        for (ids, from) in ngram.zip(parked.ngram_ids) {
            *ids = from;
        }
        held.ids = parked.ids;
        held.state.position = rows;
        if let Some(mark) = held.mark.as_mut() {
            mark.position = parked.mark;
        }
        if let (Cut::Mark(position), Some(mark)) = (cut, held.mark.as_ref()) {
            self.restore_qwen4_mark(&mut held.state, mark)
                .map_err(|error| ParkingError::Mark(Box::new(error)))?;
            let kept = usize::try_from(position).map_err(|_| ParkingError::Shape)?;
            held.ids.truncate(kept);
        }
        Ok(())
    }

    /// Test hook: fills the live conversation's rows past its used length with
    /// NaN bytes, so that a read of a row that was not copied shows.
    #[doc(hidden)]
    pub fn poison_spare_rows(&mut self) -> Result<(), ParkingError> {
        let Some(held) = self.retained.held.as_mut() else {
            return Ok(());
        };
        let rows = held.state.position();
        for (piece, used) in filled(&self.plan, &mut held.state.layers, rows)? {
            let spare = usize::try_from(piece.byte_len() - used).unwrap_or(usize::MAX);
            self.device_memory
                .populate_device_allocation_from_host(piece, used, &vec![0xFF_u8; spare])
                .map_err(ParkingError::Copy)?;
        }
        Ok(())
    }
}

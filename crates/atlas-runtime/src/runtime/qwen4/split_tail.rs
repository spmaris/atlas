//! The indexer tails of a split walk: each grouped-attention indexer keeps the
//! last `ratio` keys in a ring of slots by position, so a dropped row has
//! overwritten the slot of the key `ratio` rows before it. The tails as they
//! stood before the walk give those slots back, exact while the walk has no
//! more rows than the ring has slots. The draft head's chained rows, which
//! its position later walks again, are undone the same way.

use atlas_backend::{
    DeviceAllocation, DeviceAllocationView, DeviceAllocationViewMut, ModelBackend,
};
use atlas_core::{AttentionPlan, Operation};

use super::kernels::{Site, view, view_mut};
use super::split::Qwen4Split;
use super::state::{LayerState, Qwen4State};
use crate::{Runtime, RuntimeError};

/// A copy of one indexer's tail, `ratio` slots of `slot_bytes` each.
pub struct SplitTail<A> {
    pub(super) copy: A,
    pub(super) ratio: u64,
    pub(super) slot_bytes: u64,
}

/// The tail of `layer`, when it is a grouped attention with an indexer.
fn tail_of<A>(layer: &mut LayerState<A>) -> Option<&mut A> {
    match layer {
        LayerState::Attention { index, .. } => index.first_mut(),
        _ => None,
    }
}

impl<B: ModelBackend> Runtime<B> {
    /// The operations `state`'s layers follow.
    fn state_operations(&self) -> &[Operation] {
        match self.draft {
            Some(_) => self.plan.walk_operations(),
            None => self.plan.operations(),
        }
    }

    /// One tail copy per indexed layer of `state` (`None` elsewhere).
    pub(super) fn new_split_tails(
        &mut self,
        state: &mut Qwen4State<B::Allocation>,
    ) -> Result<Vec<Option<SplitTail<B::Allocation>>>, RuntimeError> {
        let shapes: Vec<Option<(u64, u64, u64)>> = self
            .state_operations()
            .iter()
            .zip(state.layers.iter_mut())
            .map(|(operation, layer)| {
                let indexer = match operation.attention() {
                    Some(AttentionPlan::Grouped(plan)) => plan.indexer(),
                    _ => None,
                };
                match (indexer, tail_of(layer)) {
                    (Some(indexer), Some(tail)) => Some((
                        tail.byte_len(),
                        u64::from(indexer.ratio),
                        u64::from(indexer.head_dim) * 4,
                    )),
                    _ => None,
                }
            })
            .collect();
        let mut tails = Vec::with_capacity(shapes.len());
        for shape in shapes {
            let Some((bytes, ratio, slot_bytes)) = shape else {
                tails.push(None);
                continue;
            };
            match self.device_memory.allocate_device_bytes(bytes) {
                Ok(copy) => tails.push(Some(SplitTail {
                    copy,
                    ratio,
                    slot_bytes,
                })),
                Err(error) => {
                    let _ = self.release_split_tails(tails);
                    return Err(Site::Stream.err(0, error));
                }
            }
        }
        Ok(tails)
    }

    /// Releases every tail copy, reporting the first failure.
    pub(super) fn release_split_tails(
        &mut self,
        tails: Vec<Option<SplitTail<B::Allocation>>>,
    ) -> Result<(), RuntimeError> {
        let mut first = Ok(());
        for mut tail in tails.into_iter().flatten() {
            if let Err(error) = self.device_memory.release_device_allocation(&mut tail.copy)
                && first.is_ok()
            {
                first = Err(Site::Stream.err(0, error));
            }
        }
        first
    }

    /// Copies `state`'s tails into `split` before a walk of `rows` rows.
    pub(crate) fn save_split_tails(
        &mut self,
        state: &mut Qwen4State<B::Allocation>,
        split: &mut Qwen4Split<B::Allocation>,
        rows: usize,
    ) -> Result<(), RuntimeError> {
        split.walked = rows;
        for (layer, saved) in state.layers.iter_mut().zip(split.tails.iter_mut()) {
            let (Some(tail), Some(saved)) = (tail_of(layer), saved.as_mut()) else {
                continue;
            };
            let source = view(Site::Stream, 0, &*tail)?;
            let destination = view_mut(Site::Stream, 0, &mut saved.copy)?;
            self.device_memory
                .execute_device_copy(source, destination)
                .map_err(|error| Site::Stream.err(0, error))?;
        }
        Ok(())
    }

    /// Whether `split`'s tails can undo its last walk: it saved one per
    /// indexed layer and the walk had no more rows than any ring has slots.
    pub(super) fn split_tails_fit(
        state: &mut Qwen4State<B::Allocation>,
        split: &Qwen4Split<B::Allocation>,
    ) -> bool {
        split.tails.len() == state.layers.len()
            && state
                .layers
                .iter_mut()
                .zip(&split.tails)
                .all(|(layer, saved)| match (tail_of(layer), saved) {
                    (Some(_), Some(saved)) => {
                        u64::try_from(split.walked).is_ok_and(|rows| rows <= saved.ratio)
                    }
                    (None, None) => true,
                    _ => false,
                })
    }

    /// Gives the tail slots of the `dropped` rows before `position` back as
    /// they stood before the walk.
    pub(crate) fn restore_split_tails(
        &mut self,
        state: &mut Qwen4State<B::Allocation>,
        split: &Qwen4Split<B::Allocation>,
        (position, dropped): (u64, u64),
    ) -> Result<(), RuntimeError> {
        for (layer, saved) in state.layers.iter_mut().zip(&split.tails) {
            let (Some(tail), Some(saved)) = (tail_of(layer), saved.as_ref()) else {
                continue;
            };
            for row in position.saturating_sub(dropped)..position {
                let offset = (row % saved.ratio.max(1)) * saved.slot_bytes;
                let source = DeviceAllocationView::new(&saved.copy, offset, saved.slot_bytes)
                    .map_err(|error| Site::Stream.err(0, error))?;
                let destination =
                    DeviceAllocationViewMut::new(&mut *tail, offset, saved.slot_bytes)
                        .map_err(|error| Site::Stream.err(0, error))?;
                self.device_memory
                    .execute_device_copy(source, destination)
                    .map_err(|error| Site::Stream.err(0, error))?;
            }
        }
        Ok(())
    }
}

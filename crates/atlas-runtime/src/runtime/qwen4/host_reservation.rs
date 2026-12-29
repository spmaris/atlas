//! Pinned rows taken once, before anything else takes RAM, and lent to one
//! sequence state at a time.

use std::collections::BTreeMap;
use std::sync::Arc;

use atlas_backend::{DeviceAllocation, DeviceMemoryBackend, ModelBackend};
use atlas_core::AttentionPlan;

use super::kernels::Site;
use super::lifecycle::need;
use super::state::{LayerState, Qwen4State};
use crate::runtime::forward::{RowsPlace, rows_place};
use crate::{HostAttentionError, Runtime, RuntimeError};

/// Where the pinned rows of a state came from.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum RowsSource {
    /// Allocated for the state, and released with it.
    Own,
    /// Lent by the runtime's reservation, and given back to it.
    Reservation,
}

/// Whether launched work may still use rows that came back.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum ReturnedRows {
    /// Nothing launched uses them: they may be lent as they are.
    Settled,
    /// The wait before they came back failed: wait again before lending them.
    MayBeInUse,
}

/// Keys and values of every layer in host memory for `context_rows` rows.
pub(crate) struct HostRowsReservation<A> {
    context_rows: u64,
    pub(super) returned: ReturnedRows,
    /// Keys and values by operation index; `None` while a state has them.
    layers: BTreeMap<usize, Option<[A; 2]>>,
}

impl<A: DeviceAllocation> HostRowsReservation<A> {
    /// Refuses a state of `rows` rows that the rows cannot serve now.
    pub(super) fn check(&self, rows: u64) -> Result<(), HostAttentionError> {
        if rows > self.context_rows {
            return Err(HostAttentionError::RowsTooSmall {
                rows,
                reserved: self.context_rows,
            });
        }
        if self.layers.values().any(Option::is_none) {
            return Err(HostAttentionError::RowsInUse);
        }
        Ok(())
    }

    /// Waits for launched work where returned rows may still be in use by it.
    /// After a failure they stay so.
    pub(super) fn settle<M: DeviceMemoryBackend>(
        &mut self,
        memory: &mut M,
    ) -> Result<(), RuntimeError> {
        if self.returned == ReturnedRows::MayBeInUse {
            if let Err(error) = memory.wait() {
                return Err(Site::Stream.err(0, error));
            }
            self.returned = ReturnedRows::Settled;
        }
        Ok(())
    }

    /// The keys and values of operation `operation`, if no state has them.
    pub(super) fn lend(&mut self, operation: usize) -> Option<[A; 2]> {
        self.layers.get_mut(&operation).and_then(Option::take)
    }

    pub(super) fn put_back(&mut self, operation: usize, rows: [A; 2]) {
        self.layers.insert(operation, Some(rows));
    }

    /// The allocations no state has, for release.
    pub(crate) fn into_allocations(self) -> impl Iterator<Item = A> {
        self.layers.into_values().flatten().flatten()
    }
}

impl<A: DeviceAllocation> Qwen4State<A> {
    /// Whether the state has rows to give back to a reservation.
    pub(super) fn holds_reserved_rows(&self) -> bool {
        self.rows_source == RowsSource::Reservation
            && self.layers.iter().any(|layer| {
                matches!(
                    layer,
                    LayerState::Attention {
                        place: RowsPlace::HostMemory,
                        ..
                    }
                )
            })
    }

    /// Gives the rows lent by `reserved` back to it. What else their layers
    /// hold goes to the pool, and is released with the state.
    pub(crate) fn give_back_reserved(&mut self, reserved: &mut HostRowsReservation<A>) {
        if self.rows_source != RowsSource::Reservation {
            return;
        }
        for (operation, layer) in self.layers.iter_mut().enumerate() {
            if !matches!(
                layer,
                LayerState::Attention {
                    place: RowsPlace::HostMemory,
                    ..
                }
            ) {
                continue;
            }
            if let LayerState::Attention {
                keys,
                values,
                index,
                ..
            } = std::mem::replace(layer, LayerState::None)
            {
                reserved.put_back(operation, [keys, values]);
                for piece in index {
                    self.scratch.put(piece);
                }
            }
        }
    }
}

impl<B: ModelBackend> Runtime<B> {
    /// Allocates the pinned keys and values of the layers that
    /// `with_host_attention_layers` names, for `context_rows` rows, so that a
    /// host without room for them is known now and not at the first prompt.
    /// Every later sequence state takes its pinned rows from them, one state at
    /// a time, and gives them back; a state of more rows, or a second one, is
    /// refused. With no layer in host memory this does nothing.
    ///
    /// The rows are zero once, here, and are not cleared for a later state:
    /// rows past a sequence's position are never read, and clearing would
    /// write over every one of them for each request.
    pub fn reserve_host_rows(mut self, context_rows: u64) -> Result<Self, RuntimeError> {
        let layers = self.host_attention_layers;
        if layers == 0 {
            return Ok(self);
        }
        if self.host_rows.is_some() {
            return Err(HostAttentionError::RowsReserved { layers }.into());
        }
        if self.kv_cache_store.reserved_bytes() > 0 {
            return Err(HostAttentionError::StatesExist { layers }.into());
        }
        if context_rows == 0 {
            return Err(RuntimeError::ForwardContract);
        }
        let plan = Arc::clone(&self.plan);
        let precision = plan.activation_precision();
        let mut reserved = HostRowsReservation {
            context_rows,
            returned: ReturnedRows::Settled,
            layers: BTreeMap::new(),
        };
        for (index, operation) in plan.operations().iter().enumerate() {
            let Some(AttentionPlan::Grouped(grouped)) = operation.attention() else {
                continue;
            };
            if rows_place(&plan, index, layers) == RowsPlace::Device {
                continue;
            }
            let rows = need(
                grouped
                    .cache_row_bytes(precision)
                    .and_then(|row| row.checked_mul(context_rows)),
            )
            .and_then(|bytes| self.allocate_row_pair(index, bytes));
            match rows {
                Ok(rows) => reserved.put_back(index, rows),
                Err(error) => {
                    for mut rows in reserved.into_allocations() {
                        // The primary error is the one reported; a release
                        // failure still falls back to the allocation's drop.
                        let _ = self.device_memory.release_device_allocation(&mut rows);
                    }
                    return Err(error);
                }
            }
        }
        self.host_rows = Some(reserved);
        Ok(self)
    }

    fn allocate_row_pair(
        &mut self,
        operation: usize,
        bytes: u64,
    ) -> Result<[B::Allocation; 2], RuntimeError> {
        let mut keys = match self.device_memory.allocate_host_rows(bytes) {
            Ok(rows) => rows,
            Err(error) => return Err(Site::Attention.err(operation, error)),
        };
        match self.device_memory.allocate_host_rows(bytes) {
            Ok(values) => Ok([keys, values]),
            Err(error) => {
                // The primary error is the one reported; a release failure
                // still falls back to the allocation's drop.
                let _ = self.device_memory.release_device_allocation(&mut keys);
                Err(Site::Attention.err(operation, error))
            }
        }
    }

    /// Test hook: fills the reserved rows no state has with NaN bytes, so that
    /// a read of a row the next state did not write shows.
    #[doc(hidden)]
    pub fn poison_reserved_rows(&mut self) -> Result<(), RuntimeError> {
        let Some(reserved) = self.host_rows.as_mut() else {
            return Ok(());
        };
        for rows in reserved.layers.values_mut().flatten().flatten() {
            let bytes = vec![0xFF_u8; usize::try_from(rows.byte_len()).unwrap_or(usize::MAX)];
            self.device_memory
                .populate_device_allocation_from_host(rows, 0, &bytes)
                .map_err(|error| Site::Attention.err(0, error))?;
        }
        Ok(())
    }
}

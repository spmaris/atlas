//! The runtime option that keeps attention rows in pinned host memory, and the
//! allocation of one attention layer's state in either place.

use atlas_backend::{
    DeviceAllocation, DeviceAllocationViewMut, GroupedAttentionGeometry, ModelBackend,
};
use atlas_core::{ActivationPrecision, GroupedAttentionPlan};

use super::host_reservation::HostRowsReservation;
use super::kernels::{Kernels, Site};
use super::lifecycle::need;
use super::state::LayerState;
use crate::runtime::forward::{RowsPlace, check_host_layers};
use crate::{HostAttentionError, Runtime, RuntimeError};

impl<B: ModelBackend> Runtime<B> {
    /// Keeps the keys and values of the last `layers` attention layers of a
    /// Qwen4 plan in pinned host memory, which the kernels read and write
    /// there; everything else stays on the device, and results are the same
    /// bit for bit. 0, the default, keeps every layer on the device.
    ///
    /// Refused for another plan, for more layers than the plan has, with the
    /// draft head enabled, and once a sequence state holds its reservation.
    /// Several streams are refused where their states are made.
    pub fn with_host_attention_layers(mut self, layers: u64) -> Result<Self, RuntimeError> {
        check_host_layers(&self.plan, layers)?;
        if layers > 0 && self.draft.is_some() {
            return Err(HostAttentionError::DraftHead { layers }.into());
        }
        if layers != self.host_attention_layers && self.host_rows.is_some() {
            return Err(HostAttentionError::RowsReserved { layers }.into());
        }
        if layers != self.host_attention_layers && self.kv_cache_store.reserved_bytes() > 0 {
            return Err(HostAttentionError::StatesExist { layers }.into());
        }
        self.host_attention_layers = layers;
        Ok(self)
    }
}

/// The keys or values of a cache of `geometry`: the start of `rows`, which are
/// longer when they come from a reservation for more rows.
pub(super) fn cache_view<'a, A: DeviceAllocation>(
    operation: usize,
    rows: &'a mut A,
    geometry: &GroupedAttentionGeometry,
) -> Result<DeviceAllocationViewMut<'a, A>, RuntimeError> {
    geometry
        .cache_bytes()
        .and_then(|bytes| DeviceAllocationViewMut::new(rows, 0, bytes))
        .map_err(|error| Site::Attention.err(operation, error))
}

impl<B: ModelBackend> Kernels<'_, B> {
    /// Zero-filled keys or values of `bytes` bytes where `place` says.
    fn cache_rows(&mut self, place: RowsPlace, bytes: u64) -> Result<B::Allocation, RuntimeError> {
        match place {
            RowsPlace::Device => self.zeros(Site::Attention, bytes),
            RowsPlace::HostMemory => match self.memory.allocate_host_rows(bytes) {
                Ok(rows) => Ok(rows),
                Err(error) => Err(Site::Attention.err(self.op, error)),
            },
        }
    }

    /// Gives keys or values back after a failed allocation. Pinned rows never
    /// enter the pool, whose buffers serve as device temporaries.
    fn give_back_rows(&mut self, place: RowsPlace, mut rows: B::Allocation) {
        match place {
            RowsPlace::Device => self.put(rows),
            RowsPlace::HostMemory => {
                // The primary error is the one reported; a release failure
                // here still falls back to the allocation's own drop.
                let _ = self.memory.release_device_allocation(&mut rows);
            }
        }
    }

    /// Keys and values of `bytes` bytes each where `place` says: in host
    /// memory those of `reserved`, when there is a reservation.
    fn cache_pair(
        &mut self,
        place: RowsPlace,
        reserved: Option<&mut HostRowsReservation<B::Allocation>>,
        bytes: u64,
    ) -> Result<[B::Allocation; 2], RuntimeError> {
        if let (RowsPlace::HostMemory, Some(reserved)) = (place, reserved) {
            return match reserved.lend(self.op) {
                Some(rows) => Ok(rows),
                None => Err(HostAttentionError::RowsInUse.into()),
            };
        }
        let keys = self.cache_rows(place, bytes)?;
        match self.cache_rows(place, bytes) {
            Ok(values) => Ok([keys, values]),
            Err(error) => {
                self.give_back_rows(place, keys);
                Err(error)
            }
        }
    }

    fn give_back_pair(
        &mut self,
        place: RowsPlace,
        reserved: Option<&mut HostRowsReservation<B::Allocation>>,
        [keys, values]: [B::Allocation; 2],
    ) {
        match (place, reserved) {
            (RowsPlace::HostMemory, Some(reserved)) => reserved.put_back(self.op, [keys, values]),
            _ => {
                self.give_back_rows(place, keys);
                self.give_back_rows(place, values);
            }
        }
    }

    /// The state of one attention layer for `capacity` rows, its keys and
    /// values where `place` says and its indexer pieces on the device. All of
    /// it is zero, but for rows lent by `reserved`, which may be longer and
    /// keep what they held.
    pub(super) fn attention_state(
        &mut self,
        plan: GroupedAttentionPlan,
        place: RowsPlace,
        capacity: u64,
        precision: ActivationPrecision,
        mut reserved: Option<&mut HostRowsReservation<B::Allocation>>,
    ) -> Result<LayerState<B::Allocation>, RuntimeError> {
        let bytes = need(
            plan.cache_row_bytes(precision)
                .and_then(|row| row.checked_mul(capacity)),
        )?;
        let sizes = match plan.indexer() {
            Some(indexer) => need(indexer.state_bytes(capacity, precision))?.to_vec(),
            None => Vec::new(),
        };
        let rows = self.cache_pair(place, reserved.as_deref_mut(), bytes)?;
        let mut index = Vec::with_capacity(sizes.len());
        for length in sizes {
            match self.zeros(Site::Attention, length) {
                Ok(piece) => index.push(piece),
                Err(error) => {
                    self.give_back_pair(place, reserved, rows);
                    self.recycle(&mut index);
                    return Err(error);
                }
            }
        }
        let [keys, values] = rows;
        Ok(LayerState::Attention {
            keys,
            values,
            place,
            index,
        })
    }
}

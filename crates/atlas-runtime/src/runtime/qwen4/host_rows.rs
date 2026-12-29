//! The runtime option that keeps attention rows in pinned host memory, and the
//! allocation of one attention layer's state in either place.

use atlas_backend::ModelBackend;
use atlas_core::{ActivationPrecision, GroupedAttentionPlan};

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
        if layers != self.host_attention_layers && self.kv_cache_store.reserved_bytes() > 0 {
            return Err(HostAttentionError::StatesExist { layers }.into());
        }
        self.host_attention_layers = layers;
        Ok(self)
    }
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

    /// The zeroed state of one attention layer for `capacity` rows, its keys
    /// and values where `place` says and its indexer pieces on the device.
    pub(super) fn attention_state(
        &mut self,
        plan: GroupedAttentionPlan,
        place: RowsPlace,
        capacity: u64,
        precision: ActivationPrecision,
    ) -> Result<LayerState<B::Allocation>, RuntimeError> {
        let bytes = need(
            plan.cache_row_bytes(precision)
                .and_then(|row| row.checked_mul(capacity)),
        )?;
        let sizes = match plan.indexer() {
            Some(indexer) => need(indexer.state_bytes(capacity, precision))?.to_vec(),
            None => Vec::new(),
        };
        let keys = self.cache_rows(place, bytes)?;
        let values = match self.cache_rows(place, bytes) {
            Ok(values) => values,
            Err(error) => {
                self.give_back_rows(place, keys);
                return Err(error);
            }
        };
        let mut index = Vec::with_capacity(sizes.len());
        for length in sizes {
            match self.zeros(Site::Attention, length) {
                Ok(piece) => index.push(piece),
                Err(error) => {
                    self.give_back_rows(place, keys);
                    self.give_back_rows(place, values);
                    self.recycle(&mut index);
                    return Err(error);
                }
            }
        }
        Ok(LayerState::Attention {
            keys,
            values,
            place,
            index,
        })
    }
}

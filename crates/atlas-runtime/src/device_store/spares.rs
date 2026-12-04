//! Spare allocations: an evicted group's allocations kept for the next upload.
//!
//! Spares are live backend memory, so the store accounts for them and
//! `resident + reserved + quarantined + spare <= capacity` always holds.
//! Eviction moves bytes from resident to spare; reuse moves them into the
//! active reservation; release removes them. A staging load reuses spares
//! only until its first new allocation, and releases every spare before it,
//! so a reservation is admitted against `max(bytes, spare)`, not their sum.

use super::*;

/// Held spares never exceed this many times the bytes of the group whose
/// eviction last handed over its allocations.
const SPARE_GROUPS: u64 = 2;

impl<A: DeviceAllocation> DeviceStore<A> {
    /// Takes an evicted group's allocations as spares and returns the oldest
    /// ones beyond the byte bound for the caller to release. The caller must
    /// already have removed the group, so its bytes left the resident count.
    /// With a reservation active nothing is kept.
    pub(crate) fn keep_spares(
        &mut self,
        evicted: Vec<OwnedDeviceAllocation<A>>,
    ) -> Vec<OwnedDeviceAllocation<A>> {
        if self.reservation.is_some() {
            return evicted;
        }
        let evicted_bytes = evicted.iter().fold(0_u64, |sum, allocation| {
            sum.saturating_add(allocation.byte_len)
        });
        let limit = evicted_bytes.saturating_mul(SPARE_GROUPS);
        for allocation in evicted {
            self.spare_bytes = self.spare_bytes.saturating_add(allocation.byte_len);
            self.spares.push(allocation);
        }
        let mut excess = 0;
        let mut held = self.spare_bytes;
        for allocation in &self.spares {
            if held <= limit {
                break;
            }
            held = held.saturating_sub(allocation.byte_len);
            excess += 1;
        }
        self.spare_bytes = held;
        self.spares.drain(..excess).collect()
    }

    pub(crate) fn take_spare(&mut self, group: WeightGroupId, byte_len: u64) -> Option<A> {
        let Some(reservation) = self.reservation.as_mut() else {
            return None;
        };
        if reservation.group != group {
            return None;
        }
        let reused = match reservation.reused.checked_add(byte_len) {
            Some(value) if value <= reservation.bytes => value,
            _ => return None,
        };
        let index = match self
            .spares
            .iter()
            .position(|spare| spare.byte_len == byte_len)
        {
            Some(value) => value,
            None => return None,
        };
        reservation.reused = reused;
        self.spare_bytes = self.spare_bytes.saturating_sub(byte_len);
        Some(self.spares.remove(index).allocation)
    }

    /// Takes every spare for the caller to release. Their bytes leave the
    /// accounting here; any whose release fails must be quarantined.
    pub(crate) fn take_all_spares(&mut self) -> Vec<OwnedDeviceAllocation<A>> {
        self.spare_bytes = 0;
        std::mem::take(&mut self.spares)
    }
}

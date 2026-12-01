use super::*;

impl<A: DeviceAllocation> KvCacheStore<A> {
    /// Admits `bytes` only if
    /// `resident + reserved_other + quarantined + bytes <= capacity`.
    pub(super) fn check_admission(
        &self,
        bytes: u64,
        reserved_other: u64,
    ) -> Result<(), KvCacheStoreError> {
        let used = match self
            .resident_bytes
            .checked_add(reserved_other)
            .and_then(|value| value.checked_add(self.quarantined_bytes))
            .and_then(|value| value.checked_add(bytes))
        {
            Some(value) => value,
            None => return Err(KvCacheStoreError::AccountingOverflow),
        };
        if used > self.capacity.bytes() {
            return Err(KvCacheStoreError::CapacityExceeded {
                requested: bytes,
                resident: self.resident_bytes,
                reserved: reserved_other,
                quarantined: self.quarantined_bytes,
                capacity: self.capacity.bytes(),
            });
        }
        Ok(())
    }

    pub fn reserve(&mut self, geometry: KvCacheGeometry) -> Result<KvCacheId, KvCacheStoreError> {
        if let Some(active) = self.reservation {
            return Err(KvCacheStoreError::ReservationInProgress { active: active.id });
        }
        match geometry.require_nonzero() {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        if geometry.logical_dtype != StoredDType::F32 {
            return Err(KvCacheStoreError::UnsupportedDType {
                actual: geometry.logical_dtype,
            });
        }
        let bytes = match geometry.total_bytes() {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        match self.check_admission(bytes, self.reserved_bytes()) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        let next = match self.next_id.checked_add(1) {
            Some(value) => value,
            None => return Err(KvCacheStoreError::IdentityOverflow),
        };
        let id = KvCacheId::new(next);
        self.next_id = next;
        self.reservation = Some(KvCacheReservation {
            id,
            geometry,
            bytes,
        });
        Ok(id)
    }

    pub fn cancel_reservation(&mut self, id: KvCacheId) -> Result<(), KvCacheStoreError> {
        match self.reservation {
            Some(active) if active.id == id => {
                self.reservation = None;
                Ok(())
            }
            Some(active) => Err(KvCacheStoreError::ReservationMismatch {
                requested: id,
                active: active.id,
            }),
            None => Err(KvCacheStoreError::MissingReservation { id }),
        }
    }

    pub fn commit(
        &mut self,
        id: KvCacheId,
        staged: StagedKvCache<A>,
    ) -> Result<(), Box<KvCacheCommitFailure<A>>> {
        let allocation_bytes = match self.validate_staged(id, &staged) {
            Ok(value) => value,
            Err(error) => return Err(Box::new(KvCacheCommitFailure { error, staged })),
        };
        // Quarantine may have grown since `reserve`. The single reservation is
        // the one being committed, so no other reservation is outstanding.
        match self.check_admission(allocation_bytes, 0) {
            Ok(()) => {}
            Err(error) => return Err(Box::new(KvCacheCommitFailure { error, staged })),
        }
        let next_resident = match self.resident_bytes.checked_add(allocation_bytes) {
            Some(value) => value,
            None => {
                return Err(Box::new(KvCacheCommitFailure {
                    error: KvCacheStoreError::AccountingOverflow,
                    staged,
                }));
            }
        };
        let StagedKvCache {
            id,
            geometry,
            device,
            span,
            allocations,
        } = staged;
        self.caches.insert(
            id,
            DeviceKvCache {
                id,
                geometry,
                device,
                span,
                committed_rows: 0,
                allocations,
                allocation_bytes,
            },
        );
        self.resident_bytes = next_resident;
        self.reservation = None;
        Ok(())
    }

    pub fn evict(&mut self, id: KvCacheId) -> Result<DeviceKvCache<A>, KvCacheStoreError> {
        if matches!(self.extension, Some(active) if active.id == id) {
            return Err(KvCacheStoreError::EvictionWithExtension { id });
        }
        self.remove_unchecked(id)
    }

    /// Removes a cache even with an outstanding extension, for shutdown only.
    pub(crate) fn remove_unchecked(
        &mut self,
        id: KvCacheId,
    ) -> Result<DeviceKvCache<A>, KvCacheStoreError> {
        let cache = match self.caches.remove(&id) {
            Some(value) => value,
            None => return Err(KvCacheStoreError::UnknownCache { id }),
        };
        self.resident_bytes = match self.resident_bytes.checked_sub(cache.allocation_bytes) {
            Some(value) => value,
            None => {
                self.caches.insert(id, cache);
                return Err(KvCacheStoreError::ResidentAccountingUnderflow { id });
            }
        };
        if matches!(self.extension, Some(active) if active.id == id) {
            self.extension = None;
        }
        Ok(cache)
    }
}

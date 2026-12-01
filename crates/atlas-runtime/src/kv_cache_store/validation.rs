use super::*;

impl<A: DeviceAllocation> KvCacheStore<A> {
    pub(super) fn validate_staged(
        &self,
        id: KvCacheId,
        staged: &StagedKvCache<A>,
    ) -> Result<u64, KvCacheStoreError> {
        let reservation = match self.reservation {
            Some(value) if value.id == id => value,
            Some(value) => {
                return Err(KvCacheStoreError::ReservationMismatch {
                    requested: id,
                    active: value.id,
                });
            }
            None => return Err(KvCacheStoreError::MissingReservation { id }),
        };
        if staged.id != id {
            return Err(KvCacheStoreError::StagedIdentityMismatch {
                requested: id,
                staged: staged.id,
            });
        }
        if staged.geometry.logical_dtype != StoredDType::F32 {
            return Err(KvCacheStoreError::LogicalDTypeMismatch {
                actual: staged.geometry.logical_dtype,
            });
        }
        if staged.geometry != reservation.geometry {
            return Err(KvCacheStoreError::GeometryMismatch {
                expected: reservation.geometry,
                actual: staged.geometry,
            });
        }
        if staged.device != self.device {
            return Err(KvCacheStoreError::DeviceMismatch {
                expected: self.device,
                actual: staged.device,
            });
        }
        let mut allocation_bytes = 0_u64;
        for (index, owned) in staged.allocations.iter().enumerate() {
            if owned.allocation.is_released() {
                return Err(KvCacheStoreError::AllocationReleased { index });
            }
            if owned.allocation.device_id() != self.device {
                return Err(KvCacheStoreError::AllocationDeviceMismatch {
                    index,
                    expected: self.device,
                    actual: owned.allocation.device_id(),
                });
            }
            if owned.allocation.byte_len() != owned.byte_len {
                return Err(KvCacheStoreError::AllocationByteMismatch {
                    index,
                    expected: owned.byte_len,
                    actual: owned.allocation.byte_len(),
                });
            }
            allocation_bytes = match allocation_bytes.checked_add(owned.byte_len) {
                Some(value) => value,
                None => return Err(KvCacheStoreError::AccountingOverflow),
            };
        }
        if allocation_bytes != reservation.bytes {
            return Err(KvCacheStoreError::ReservationByteMismatch {
                reserved: reservation.bytes,
                staged: allocation_bytes,
            });
        }
        let owned = match staged.allocations.get(staged.span.allocation_index) {
            Some(value) => value,
            None => {
                return Err(KvCacheStoreError::MissingAllocation {
                    index: staged.span.allocation_index,
                });
            }
        };
        if staged.span.length != reservation.bytes {
            return Err(KvCacheStoreError::SpanLengthMismatch {
                expected: reservation.bytes,
                actual: staged.span.length,
            });
        }
        let end = match staged.span.offset.checked_add(staged.span.length) {
            Some(value) => value,
            None => return Err(KvCacheStoreError::SpanOverflow),
        };
        if end > owned.byte_len {
            return Err(KvCacheStoreError::SpanOutOfBounds {
                offset: staged.span.offset,
                length: staged.span.length,
                allocation_bytes: owned.byte_len,
            });
        }
        Ok(allocation_bytes)
    }
}

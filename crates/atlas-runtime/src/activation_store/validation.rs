use super::*;

impl<A: DeviceAllocation> DeviceActivationStore<A> {
    pub(super) fn validate_staged(
        &self,
        id: ActivationId,
        staged: &StagedDeviceActivation<A>,
    ) -> Result<u64, ActivationStoreError> {
        let reservation = match self.reservation {
            Some(value) if value.id == id => value,
            Some(value) => {
                return Err(ActivationStoreError::ReservationMismatch {
                    requested: id,
                    active: value.id,
                });
            }
            None => return Err(ActivationStoreError::MissingReservation { id }),
        };
        if staged.id != id {
            return Err(ActivationStoreError::StagedIdentityMismatch {
                requested: id,
                staged: staged.id,
            });
        }
        if staged.logical_dtype != StoredDType::F32 {
            return Err(ActivationStoreError::LogicalDTypeMismatch {
                actual: staged.logical_dtype,
            });
        }
        if staged.shape.len() != 2 || staged.shape[0] == 0 {
            return Err(ActivationStoreError::ShapeMismatch {
                actual: staged.shape.clone(),
            });
        }
        let expected_bytes = match staged.shape[0]
            .checked_mul(staged.shape[1])
            .and_then(|elements| elements.checked_mul(4))
        {
            Some(value) => value,
            None => return Err(ActivationStoreError::ShapeByteOverflow),
        };
        if expected_bytes != staged.byte_len {
            return Err(ActivationStoreError::LogicalByteMismatch {
                expected: expected_bytes,
                actual: staged.byte_len,
            });
        }
        if staged.device != self.device {
            return Err(ActivationStoreError::DeviceMismatch {
                expected: self.device,
                actual: staged.device,
            });
        }
        let mut allocation_bytes = 0_u64;
        for (index, owned) in staged.allocations.iter().enumerate() {
            if owned.allocation.is_released() {
                return Err(ActivationStoreError::AllocationReleased { index });
            }
            if owned.allocation.device_id() != self.device {
                return Err(ActivationStoreError::AllocationDeviceMismatch {
                    index,
                    expected: self.device,
                    actual: owned.allocation.device_id(),
                });
            }
            if owned.allocation.byte_len() != owned.byte_len {
                return Err(ActivationStoreError::AllocationByteMismatch {
                    index,
                    expected: owned.byte_len,
                    actual: owned.allocation.byte_len(),
                });
            }
            allocation_bytes = match allocation_bytes.checked_add(owned.byte_len) {
                Some(value) => value,
                None => return Err(ActivationStoreError::AccountingOverflow),
            };
        }
        if allocation_bytes != reservation.bytes {
            return Err(ActivationStoreError::ReservationByteMismatch {
                reserved: reservation.bytes,
                staged: allocation_bytes,
            });
        }
        let owned = match staged.allocations.get(staged.span.allocation_index) {
            Some(value) => value,
            None => {
                return Err(ActivationStoreError::MissingAllocation {
                    index: staged.span.allocation_index,
                });
            }
        };
        if staged.span.length != staged.byte_len {
            return Err(ActivationStoreError::SpanLengthMismatch {
                expected: staged.byte_len,
                actual: staged.span.length,
            });
        }
        let end = match staged.span.offset.checked_add(staged.span.length) {
            Some(value) => value,
            None => return Err(ActivationStoreError::SpanOverflow),
        };
        if end > owned.byte_len {
            return Err(ActivationStoreError::SpanOutOfBounds {
                offset: staged.span.offset,
                length: staged.span.length,
                allocation_bytes: owned.byte_len,
            });
        }
        Ok(allocation_bytes)
    }
}

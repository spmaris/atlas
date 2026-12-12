use super::*;

impl<A: DeviceAllocation> DeviceStore<A> {
    pub(crate) fn reserve_group(
        &mut self,
        group: WeightGroupId,
        bytes: u64,
    ) -> Result<(), DeviceStoreError> {
        if self.groups.contains_key(&group) {
            return Err(DeviceStoreError::GroupAlreadyResident { group });
        }
        if let Some(active) = self.reservation {
            return Err(DeviceStoreError::ReservationInProgress {
                requested_group: group,
                active_group: active.group,
            });
        }
        let committed = match self.resident_bytes.checked_add(self.quarantined_bytes) {
            Some(value) => value,
            None => {
                return Err(DeviceStoreError::AccountingOverflow {
                    group,
                    resident: self.resident_bytes,
                    requested: bytes,
                });
            }
        };
        // Held spares count once: the load reuses them or releases them all
        // before its first new allocation, so they cover part of `bytes`.
        let used = match committed.checked_add(bytes.max(self.spare_bytes)) {
            Some(value) => value,
            None => {
                return Err(DeviceStoreError::AccountingOverflow {
                    group,
                    resident: self.resident_bytes,
                    requested: bytes,
                });
            }
        };
        if used > self.capacity.bytes() {
            return Err(DeviceStoreError::CapacityExceeded {
                group,
                requested: bytes,
                resident: self.resident_bytes,
                reserved: 0,
                quarantined: self.quarantined_bytes,
                capacity: self.capacity.bytes(),
            });
        }
        self.reservation = Some(DeviceReservation {
            group,
            bytes,
            reused: 0,
        });
        Ok(())
    }

    pub(crate) fn cancel_reservation(
        &mut self,
        group: WeightGroupId,
    ) -> Result<(), DeviceStoreError> {
        match self.reservation {
            Some(active) if active.group == group => {
                self.reservation = None;
                Ok(())
            }
            Some(active) => Err(DeviceStoreError::ReservationGroupMismatch {
                requested_group: group,
                active_group: active.group,
            }),
            None => Err(DeviceStoreError::MissingReservation { group }),
        }
    }

    pub(crate) fn commit_group(
        &mut self,
        group: WeightGroupId,
        expected_tensors: &BTreeSet<TensorId>,
        expected_tensor_bytes: u64,
        staged: StagedDeviceWeightGroup<A>,
    ) -> Result<(), DeviceStoreCommitFailure<A>> {
        match self.validate_staged_group(group, expected_tensors, expected_tensor_bytes, &staged) {
            Ok(totals) => {
                let StagedDeviceWeightGroup {
                    group_id,
                    allocations,
                    tensors,
                } = staged;
                let mut keyed = BTreeMap::new();
                for tensor in tensors {
                    keyed.insert(tensor.tensor_id, tensor);
                }
                self.groups.insert(
                    group,
                    DeviceWeightGroup {
                        group_id,
                        allocations,
                        tensors: keyed,
                        allocation_bytes: totals.allocation_bytes,
                        tensor_bytes: totals.tensor_bytes,
                    },
                );
                self.resident_bytes = totals.next_resident;
                self.reservation = None;
                Ok(())
            }
            Err(error) => Err(DeviceStoreCommitFailure {
                error: Box::new(error),
                staged,
            }),
        }
    }

    pub(crate) fn remove_complete_group(
        &mut self,
        group: WeightGroupId,
        expected_tensors: &BTreeSet<TensorId>,
        expected_tensor_bytes: u64,
    ) -> Result<DeviceWeightGroup<A>, DeviceStoreError> {
        match self.validate_complete_group(group, expected_tensors, expected_tensor_bytes) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        self.remove_group_unchecked(group)
    }

    /// This exists for cleanup paths that must recover ownership of a group
    /// whose invariants are already known to be broken.
    pub(crate) fn remove_group_unchecked(
        &mut self,
        group: WeightGroupId,
    ) -> Result<DeviceWeightGroup<A>, DeviceStoreError> {
        let stored = match self.groups.remove(&group) {
            Some(value) => value,
            None => return Err(DeviceStoreError::MissingGroup { group }),
        };
        self.generation = self.generation.wrapping_add(1);
        self.resident_bytes = match self.resident_bytes.checked_sub(stored.allocation_bytes) {
            Some(value) => value,
            None => {
                let bytes = stored.allocation_bytes;
                let resident = self.resident_bytes;
                self.groups.insert(group, stored);
                return Err(DeviceStoreError::ResidentAccountingUnderflow {
                    group,
                    resident,
                    removed: bytes,
                });
            }
        };
        Ok(stored)
    }
}

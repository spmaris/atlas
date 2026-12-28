use super::*;

impl<A: DeviceAllocation> DeviceActivationStore<A> {
    pub fn reserve(&mut self, bytes: u64) -> Result<ActivationId, ActivationStoreError> {
        if bytes == 0 {
            return Err(ActivationStoreError::ZeroByteActivation);
        }
        if let Some(active) = self.reservation {
            return Err(ActivationStoreError::ReservationInProgress { active: active.id });
        }
        let used = match self
            .resident_bytes
            .checked_add(self.quarantined_bytes)
            .and_then(|value| value.checked_add(self.retiring_bytes))
            .and_then(|value| value.checked_add(bytes))
        {
            Some(value) => value,
            None => return Err(ActivationStoreError::AccountingOverflow),
        };
        if used > self.capacity.bytes() {
            return Err(ActivationStoreError::CapacityExceeded {
                requested: bytes,
                resident: self.resident_bytes,
                reserved: 0,
                quarantined: self.quarantined_bytes,
                capacity: self.capacity.bytes(),
            });
        }
        let next = match self.next_id.checked_add(1) {
            Some(value) => value,
            None => return Err(ActivationStoreError::IdentityOverflow),
        };
        let id = ActivationId::new(next);
        self.next_id = next;
        self.reservation = Some(ActivationReservation { id, bytes });
        Ok(id)
    }

    pub fn cancel_reservation(&mut self, id: ActivationId) -> Result<(), ActivationStoreError> {
        match self.reservation {
            Some(active) if active.id == id => {
                self.reservation = None;
                Ok(())
            }
            Some(active) => Err(ActivationStoreError::ReservationMismatch {
                requested: id,
                active: active.id,
            }),
            None => Err(ActivationStoreError::MissingReservation { id }),
        }
    }

    pub fn commit(
        &mut self,
        id: ActivationId,
        staged: StagedDeviceActivation<A>,
    ) -> Result<(), Box<ActivationStoreCommitFailure<A>>> {
        let allocation_bytes = match self.validate_staged(id, &staged) {
            Ok(value) => value,
            Err(error) => return Err(Box::new(ActivationStoreCommitFailure { error, staged })),
        };
        #[cfg(test)]
        if self.fail_next_commit == Some(0) {
            self.fail_next_commit = None;
            return Err(Box::new(ActivationStoreCommitFailure {
                error: ActivationStoreError::AccountingOverflow,
                staged,
            }));
        }
        #[cfg(test)]
        if let Some(remaining) = self.fail_next_commit.as_mut() {
            *remaining -= 1;
        }
        let next_resident = match self.resident_bytes.checked_add(allocation_bytes) {
            Some(value) => value,
            None => {
                return Err(Box::new(ActivationStoreCommitFailure {
                    error: ActivationStoreError::AccountingOverflow,
                    staged,
                }));
            }
        };
        let StagedDeviceActivation {
            id,
            logical_dtype,
            shape,
            byte_len,
            device,
            span,
            allocations,
        } = staged;
        self.activations.insert(
            id,
            DeviceActivation {
                id,
                logical_dtype,
                shape,
                byte_len,
                device,
                span,
                allocations,
                allocation_bytes,
            },
        );
        self.resident_bytes = next_resident;
        self.reservation = None;
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn fail_next_commit_for_test(&mut self) {
        self.fail_next_commit = Some(0);
    }

    #[cfg(test)]
    pub(crate) fn fail_commit_after_for_test(&mut self, successful_commits: u64) {
        self.fail_next_commit = Some(successful_commits);
    }

    /// Lets `write` launch work that reads other activations of this store and
    /// writes the committed activation `id`. `write` gets the store without
    /// `id`, so that no input can be the output, the allocation `id` lies in,
    /// and its place there. The activation keeps its bytes throughout and is
    /// back in the store whatever `write` returns.
    pub fn write_in_place<T>(
        &mut self,
        id: ActivationId,
        write: impl FnOnce(&Self, &mut A, DeviceActivationSpan) -> T,
    ) -> Result<T, ActivationStoreError> {
        let mut target = match self.activations.remove(&id) {
            Some(value) => value,
            None => return Err(ActivationStoreError::UnknownActivation { id }),
        };
        let span = target.span;
        let index = span.allocation_index();
        let written = match target.allocations.get_mut(index) {
            Some(owned) => Ok(write(self, owned.allocation_mut(), span)),
            None => Err(ActivationStoreError::MissingAllocation { index }),
        };
        self.activations.insert(id, target);
        written
    }

    pub fn remove(
        &mut self,
        id: ActivationId,
    ) -> Result<DeviceActivation<A>, ActivationStoreError> {
        let activation = match self.activations.remove(&id) {
            Some(value) => value,
            None => return Err(ActivationStoreError::UnknownActivation { id }),
        };
        self.resident_bytes = match self.resident_bytes.checked_sub(activation.allocation_bytes) {
            Some(value) => value,
            None => {
                self.activations.insert(id, activation);
                return Err(ActivationStoreError::ResidentAccountingUnderflow { id });
            }
        };
        Ok(activation)
    }
}

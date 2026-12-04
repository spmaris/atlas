use std::collections::{BTreeMap, BTreeSet};

use atlas_checkpoint::{OwnedTensorPayload, PayloadBuffer, ShardId};
use atlas_core::{StoredDType, TensorId, WeightGroupId};

use crate::HostStoreError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HostStoreCapacity(u64);

impl HostStoreCapacity {
    #[must_use]
    pub const fn new(bytes: u64) -> Self {
        Self(bytes)
    }

    #[must_use]
    pub const fn bytes(self) -> u64 {
        self.0
    }
}

pub struct HostTensorBuffer {
    tensor_id: TensorId,
    payload: OwnedTensorPayload,
}

impl HostTensorBuffer {
    #[must_use]
    pub(crate) const fn new(tensor_id: TensorId, payload: OwnedTensorPayload) -> Self {
        Self { tensor_id, payload }
    }

    #[must_use]
    pub const fn tensor_id(&self) -> TensorId {
        self.tensor_id
    }

    #[must_use]
    pub fn logical_name(&self) -> &str {
        self.payload.logical_name()
    }

    #[must_use]
    pub const fn shard_id(&self) -> ShardId {
        self.payload.shard_id()
    }

    #[must_use]
    pub const fn absolute_range(&self) -> &std::ops::Range<u64> {
        self.payload.absolute_range()
    }

    #[must_use]
    pub const fn stored_dtype(&self) -> StoredDType {
        self.payload.stored_dtype()
    }

    #[must_use]
    pub fn shape(&self) -> &[u64] {
        self.payload.shape()
    }

    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        self.payload.bytes()
    }

    #[must_use]
    pub fn byte_len(&self) -> u64 {
        self.payload.byte_len()
    }

    pub(crate) fn into_payload_buffer(self) -> PayloadBuffer {
        self.payload.into_buffer()
    }
}

pub struct HostWeightGroup {
    group_id: WeightGroupId,
    tensors: BTreeMap<TensorId, HostTensorBuffer>,
    byte_len: u64,
}

impl HostWeightGroup {
    #[must_use]
    pub const fn group_id(&self) -> WeightGroupId {
        self.group_id
    }

    #[must_use]
    pub const fn byte_len(&self) -> u64 {
        self.byte_len
    }

    #[must_use]
    pub fn tensor(&self, tensor: TensorId) -> Option<&HostTensorBuffer> {
        self.tensors.get(&tensor)
    }

    pub fn tensors(&self) -> impl ExactSizeIterator<Item = &HostTensorBuffer> {
        self.tensors.values()
    }

    pub(crate) fn into_payload_buffers(self) -> impl Iterator<Item = PayloadBuffer> {
        self.tensors
            .into_values()
            .map(HostTensorBuffer::into_payload_buffer)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct HostReservation {
    group: WeightGroupId,
    bytes: u64,
}

pub struct HostStore {
    capacity: HostStoreCapacity,
    resident_bytes: u64,
    reservation: Option<HostReservation>,
    groups: BTreeMap<WeightGroupId, HostWeightGroup>,
}

impl HostStore {
    #[must_use]
    pub(crate) const fn new(capacity: HostStoreCapacity) -> Self {
        Self {
            capacity,
            resident_bytes: 0,
            reservation: None,
            groups: BTreeMap::new(),
        }
    }

    #[must_use]
    pub const fn capacity(&self) -> HostStoreCapacity {
        self.capacity
    }

    #[must_use]
    pub const fn resident_bytes(&self) -> u64 {
        self.resident_bytes
    }

    #[must_use]
    pub const fn reserved_bytes(&self) -> u64 {
        match self.reservation {
            Some(reservation) => reservation.bytes,
            None => 0,
        }
    }

    #[must_use]
    pub const fn available_bytes(&self) -> u64 {
        let used = self.resident_bytes.saturating_add(self.reserved_bytes());
        self.capacity.bytes().saturating_sub(used)
    }

    #[must_use]
    pub(crate) const fn reservation_group(&self) -> Option<WeightGroupId> {
        match self.reservation {
            Some(reservation) => Some(reservation.group),
            None => None,
        }
    }

    #[must_use]
    pub fn group(&self, group: WeightGroupId) -> Option<&HostWeightGroup> {
        self.groups.get(&group)
    }

    pub(crate) fn groups(&self) -> impl Iterator<Item = &HostWeightGroup> {
        self.groups.values()
    }

    #[must_use]
    pub fn tensor(&self, group: WeightGroupId, tensor: TensorId) -> Option<&HostTensorBuffer> {
        self.groups
            .get(&group)
            .and_then(|stored| stored.tensor(tensor))
    }

    pub(crate) fn reserve_group(
        &mut self,
        group: WeightGroupId,
        bytes: u64,
    ) -> Result<(), HostStoreError> {
        if self.groups.contains_key(&group) {
            return Err(HostStoreError::GroupAlreadyResident { group });
        }
        if let Some(active) = self.reservation {
            return Err(HostStoreError::ReservationInProgress {
                requested_group: group,
                active_group: active.group,
            });
        }
        let used = match self.resident_bytes.checked_add(bytes) {
            Some(value) => value,
            None => {
                return Err(HostStoreError::AccountingOverflow {
                    group,
                    resident: self.resident_bytes,
                    requested: bytes,
                });
            }
        };
        if used > self.capacity.bytes() {
            return Err(HostStoreError::CapacityExceeded {
                group,
                requested: bytes,
                resident: self.resident_bytes,
                reserved: 0,
                capacity: self.capacity.bytes(),
            });
        }
        self.reservation = Some(HostReservation { group, bytes });
        Ok(())
    }

    pub(crate) fn cancel_reservation(
        &mut self,
        group: WeightGroupId,
    ) -> Result<(), HostStoreError> {
        match self.reservation {
            Some(active) if active.group == group => {
                self.reservation = None;
                Ok(())
            }
            Some(active) => Err(HostStoreError::ReservationGroupMismatch {
                requested_group: group,
                active_group: active.group,
            }),
            None => Err(HostStoreError::MissingReservation { group }),
        }
    }

    pub(crate) fn commit_group(
        &mut self,
        group: WeightGroupId,
        expected_tensors: &BTreeSet<TensorId>,
        expected_bytes: u64,
        buffers: Vec<HostTensorBuffer>,
    ) -> Result<(), HostStoreError> {
        let reservation = match self.reservation {
            Some(value) if value.group == group => value,
            Some(value) => {
                return Err(HostStoreError::ReservationGroupMismatch {
                    requested_group: group,
                    active_group: value.group,
                });
            }
            None => return Err(HostStoreError::MissingReservation { group }),
        };
        if reservation.bytes != expected_bytes {
            return Err(HostStoreError::ReservationByteMismatch {
                group,
                reserved: reservation.bytes,
                expected: expected_bytes,
            });
        }
        if self.groups.contains_key(&group) {
            return Err(HostStoreError::GroupAlreadyResident { group });
        }
        let mut tensors = BTreeMap::new();
        let mut actual_bytes = 0_u64;
        for buffer in buffers {
            let tensor = buffer.tensor_id();
            actual_bytes = match actual_bytes.checked_add(buffer.byte_len()) {
                Some(value) => value,
                None => return Err(HostStoreError::GroupByteOverflow { group }),
            };
            if tensors.insert(tensor, buffer).is_some() {
                return Err(HostStoreError::DuplicateTensor { group, tensor });
            }
        }
        let actual_tensors: BTreeSet<TensorId> = tensors.keys().copied().collect();
        if actual_tensors != *expected_tensors {
            return Err(HostStoreError::MembershipMismatch {
                group,
                expected: expected_tensors.len(),
                actual: actual_tensors.len(),
            });
        }
        if actual_bytes != expected_bytes {
            return Err(HostStoreError::GroupByteMismatch {
                group,
                expected: expected_bytes,
                actual: actual_bytes,
            });
        }
        let next_resident = match self.resident_bytes.checked_add(actual_bytes) {
            Some(value) => value,
            None => return Err(HostStoreError::GroupByteOverflow { group }),
        };
        self.groups.insert(
            group,
            HostWeightGroup {
                group_id: group,
                tensors,
                byte_len: actual_bytes,
            },
        );
        self.resident_bytes = next_resident;
        self.reservation = None;
        Ok(())
    }

    pub(crate) fn validate_complete_group(
        &self,
        group: WeightGroupId,
        expected_tensors: &BTreeSet<TensorId>,
        expected_bytes: u64,
    ) -> Result<(), HostStoreError> {
        let stored = match self.groups.get(&group) {
            Some(value) => value,
            None => return Err(HostStoreError::MissingGroup { group }),
        };
        let actual_tensors: BTreeSet<TensorId> = stored.tensors.keys().copied().collect();
        if actual_tensors != *expected_tensors {
            return Err(HostStoreError::MembershipMismatch {
                group,
                expected: expected_tensors.len(),
                actual: actual_tensors.len(),
            });
        }
        if stored.byte_len != expected_bytes {
            return Err(HostStoreError::GroupByteMismatch {
                group,
                expected: expected_bytes,
                actual: stored.byte_len,
            });
        }
        Ok(())
    }

    pub(crate) fn remove_complete_group(
        &mut self,
        group: WeightGroupId,
        expected_tensors: &BTreeSet<TensorId>,
        expected_bytes: u64,
    ) -> Result<HostWeightGroup, HostStoreError> {
        match self.validate_complete_group(group, expected_tensors, expected_bytes) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        let stored = match self.groups.remove(&group) {
            Some(value) => value,
            None => return Err(HostStoreError::MissingGroup { group }),
        };
        self.resident_bytes = match self.resident_bytes.checked_sub(stored.byte_len) {
            Some(value) => value,
            None => {
                let bytes = stored.byte_len;
                self.groups.insert(group, stored);
                return Err(HostStoreError::ResidentAccountingUnderflow {
                    group,
                    resident: self.resident_bytes,
                    removed: bytes,
                });
            }
        };
        Ok(stored)
    }

    pub(crate) fn rollback_group(&mut self, group: WeightGroupId) -> Result<(), HostStoreError> {
        let stored = match self.groups.remove(&group) {
            Some(value) => value,
            None => return Err(HostStoreError::MissingGroup { group }),
        };
        self.resident_bytes = match self.resident_bytes.checked_sub(stored.byte_len) {
            Some(value) => value,
            None => {
                let bytes = stored.byte_len;
                self.groups.insert(group, stored);
                return Err(HostStoreError::ResidentAccountingUnderflow {
                    group,
                    resident: self.resident_bytes,
                    removed: bytes,
                });
            }
        };
        Ok(())
    }
}

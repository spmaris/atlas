use std::collections::{BTreeMap, BTreeSet};

use atlas_backend::{DeviceAllocation, DeviceId};
use atlas_core::{StoredDType, TensorId, TensorRole, WeightGroupId};

use crate::DeviceStoreError;
mod lifecycle;
mod spares;
mod validation;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DeviceStoreCapacity(u64);

impl DeviceStoreCapacity {
    #[must_use]
    pub const fn new(bytes: u64) -> Self {
        Self(bytes)
    }

    #[must_use]
    pub const fn bytes(self) -> u64 {
        self.0
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DeviceAllocationSpan {
    pub(crate) allocation_index: usize,
    pub(crate) offset: u64,
    pub(crate) length: u64,
}

impl DeviceAllocationSpan {
    #[must_use]
    pub const fn new(allocation_index: usize, offset: u64, length: u64) -> Self {
        Self {
            allocation_index,
            offset,
            length,
        }
    }

    #[must_use]
    pub const fn allocation_index(&self) -> usize {
        self.allocation_index
    }

    #[must_use]
    pub const fn offset(&self) -> u64 {
        self.offset
    }

    #[must_use]
    pub const fn length(&self) -> u64 {
        self.length
    }
}

pub struct OwnedDeviceAllocation<A> {
    pub(crate) allocation: A,
    pub(crate) byte_len: u64,
}

impl<A> OwnedDeviceAllocation<A> {
    #[must_use]
    pub const fn allocation(&self) -> &A {
        &self.allocation
    }

    #[must_use]
    pub const fn byte_len(&self) -> u64 {
        self.byte_len
    }

    pub(crate) fn allocation_mut(&mut self) -> &mut A {
        &mut self.allocation
    }
}

pub struct DeviceTensorBuffer {
    pub(crate) tensor_id: TensorId,
    pub(crate) role: TensorRole,
    pub(crate) logical_name: String,
    pub(crate) stored_dtype: StoredDType,
    pub(crate) shape: Vec<u64>,
    pub(crate) byte_len: u64,
    pub(crate) device_id: DeviceId,
    pub(crate) span: DeviceAllocationSpan,
}

impl DeviceTensorBuffer {
    #[must_use]
    pub const fn tensor_id(&self) -> TensorId {
        self.tensor_id
    }
    #[must_use]
    pub const fn role(&self) -> TensorRole {
        self.role
    }
    #[must_use]
    pub fn logical_name(&self) -> &str {
        &self.logical_name
    }
    #[must_use]
    pub const fn stored_dtype(&self) -> StoredDType {
        self.stored_dtype
    }
    #[must_use]
    pub fn shape(&self) -> &[u64] {
        &self.shape
    }
    #[must_use]
    pub const fn byte_len(&self) -> u64 {
        self.byte_len
    }
    #[must_use]
    pub const fn device_id(&self) -> DeviceId {
        self.device_id
    }
    #[must_use]
    pub const fn span(&self) -> &DeviceAllocationSpan {
        &self.span
    }
}

pub struct DeviceWeightGroup<A> {
    group_id: WeightGroupId,
    allocations: Vec<OwnedDeviceAllocation<A>>,
    tensors: BTreeMap<TensorId, DeviceTensorBuffer>,
    allocation_bytes: u64,
    tensor_bytes: u64,
}

impl<A> DeviceWeightGroup<A> {
    #[must_use]
    pub const fn group_id(&self) -> WeightGroupId {
        self.group_id
    }
    #[must_use]
    pub fn allocations(&self) -> &[OwnedDeviceAllocation<A>] {
        &self.allocations
    }
    #[must_use]
    pub const fn allocation_bytes(&self) -> u64 {
        self.allocation_bytes
    }
    #[must_use]
    pub const fn tensor_bytes(&self) -> u64 {
        self.tensor_bytes
    }
    #[must_use]
    pub fn tensor(&self, tensor: TensorId) -> Option<&DeviceTensorBuffer> {
        self.tensors.get(&tensor)
    }
    pub fn tensors(&self) -> impl ExactSizeIterator<Item = &DeviceTensorBuffer> {
        self.tensors.values()
    }

    pub(crate) fn into_allocations(self) -> Vec<OwnedDeviceAllocation<A>> {
        self.allocations
    }
}

pub struct StagedDeviceWeightGroup<A> {
    group_id: WeightGroupId,
    allocations: Vec<OwnedDeviceAllocation<A>>,
    tensors: Vec<DeviceTensorBuffer>,
}

impl<A> StagedDeviceWeightGroup<A> {
    #[must_use]
    pub fn new(group_id: WeightGroupId) -> Self {
        Self {
            group_id,
            allocations: Vec::new(),
            tensors: Vec::new(),
        }
    }

    #[must_use]
    pub const fn group_id(&self) -> WeightGroupId {
        self.group_id
    }

    pub fn push_allocation(&mut self, allocation: A, byte_len: u64) -> usize {
        let index = self.allocations.len();
        self.allocations.push(OwnedDeviceAllocation {
            allocation,
            byte_len,
        });
        index
    }

    pub fn push_tensor(&mut self, tensor: DeviceTensorBuffer) {
        self.tensors.push(tensor);
    }

    #[must_use]
    pub fn allocations(&self) -> &[OwnedDeviceAllocation<A>] {
        &self.allocations
    }

    pub(crate) fn into_allocations(self) -> Vec<OwnedDeviceAllocation<A>> {
        self.allocations
    }
}

pub struct DeviceStoreCommitFailure<A> {
    error: Box<DeviceStoreError>,
    staged: StagedDeviceWeightGroup<A>,
}

impl<A> DeviceStoreCommitFailure<A> {
    #[must_use]
    pub fn error(&self) -> &DeviceStoreError {
        &self.error
    }

    #[must_use]
    pub const fn staged(&self) -> &StagedDeviceWeightGroup<A> {
        &self.staged
    }

    pub(crate) fn into_parts(self) -> (DeviceStoreError, StagedDeviceWeightGroup<A>) {
        (*self.error, self.staged)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct DeviceReservation {
    group: WeightGroupId,
    bytes: u64,
    reused: u64,
}

pub struct DeviceStore<A> {
    device: DeviceId,
    capacity: DeviceStoreCapacity,
    resident_bytes: u64,
    /// Bytes whose physical release is not known to have happened.
    ///
    /// When an explicit release fails, the allocation retains its native
    /// resource for one `Drop` fallback, but that fallback's result cannot be
    /// observed by the runtime. Those bytes are therefore withheld from
    /// available capacity permanently rather than trusted to have been freed.
    quarantined_bytes: u64,
    reservation: Option<DeviceReservation>,
    groups: BTreeMap<WeightGroupId, DeviceWeightGroup<A>>,
    /// Allocations of evicted groups kept for the next upload. They are
    /// physically live, so their bytes are part of the accounting: see
    /// `spares.rs`.
    spares: Vec<OwnedDeviceAllocation<A>>,
    spare_bytes: u64,
    /// Advances whenever a resident group's memory may be removed or reused,
    /// so a record of device addresses taken at one value is current only
    /// while the value is unchanged.
    generation: u64,
}

impl<A: DeviceAllocation> DeviceStore<A> {
    #[must_use]
    pub(crate) fn new(capacity: DeviceStoreCapacity, device: DeviceId) -> Self {
        Self {
            device,
            capacity,
            resident_bytes: 0,
            quarantined_bytes: 0,
            reservation: None,
            groups: BTreeMap::new(),
            spares: Vec::new(),
            spare_bytes: 0,
            generation: 0,
        }
    }

    #[must_use]
    pub const fn device(&self) -> DeviceId {
        self.device
    }

    #[must_use]
    pub const fn capacity(&self) -> DeviceStoreCapacity {
        self.capacity
    }

    #[must_use]
    pub const fn resident_bytes(&self) -> u64 {
        self.resident_bytes
    }

    /// Bytes of the active reservation that held spares do not cover: the
    /// part already backed by reused spares plus whatever of the rest exceeds
    /// the spares still held. While no spare is held this is the whole
    /// reservation. Spares can cover it because a staging load either reuses
    /// a spare or releases every spare before its first new allocation.
    #[must_use]
    pub const fn reserved_bytes(&self) -> u64 {
        match self.reservation {
            Some(reservation) => {
                let pending = reservation.bytes.saturating_sub(reservation.reused);
                reservation
                    .reused
                    .saturating_add(pending.saturating_sub(self.spare_bytes))
            }
            None => 0,
        }
    }

    #[must_use]
    pub const fn spare_bytes(&self) -> u64 {
        self.spare_bytes
    }

    #[must_use]
    pub const fn quarantined_bytes(&self) -> u64 {
        self.quarantined_bytes
    }

    #[must_use]
    pub const fn available_bytes(&self) -> u64 {
        let used = self
            .resident_bytes
            .saturating_add(self.reserved_bytes())
            .saturating_add(self.quarantined_bytes)
            .saturating_add(self.spare_bytes);
        self.capacity.bytes().saturating_sub(used)
    }

    /// Permanently withholds bytes whose physical release is uncertain.
    ///
    /// This is deliberately applied when the *explicit* release fails and never
    /// consults the `Drop` fallback, so capacity accounting cannot depend on an
    /// unobservable outcome. Over-withholding is the safe direction: it can
    /// only refuse work, never admit work the device cannot hold.
    pub(crate) fn quarantine_bytes(&mut self, bytes: u64) -> Result<(), DeviceStoreError> {
        if bytes == 0 {
            return Ok(());
        }
        match self.quarantined_bytes.checked_add(bytes) {
            Some(value) => {
                self.quarantined_bytes = value;
                Ok(())
            }
            None => Err(DeviceStoreError::QuarantineOverflow {
                quarantined: self.quarantined_bytes,
                requested: bytes,
            }),
        }
    }

    #[must_use]
    pub const fn reservation_group(&self) -> Option<WeightGroupId> {
        match self.reservation {
            Some(reservation) => Some(reservation.group),
            None => None,
        }
    }

    #[must_use]
    pub fn group(&self, group: WeightGroupId) -> Option<&DeviceWeightGroup<A>> {
        self.groups.get(&group)
    }

    #[must_use]
    pub fn tensor(&self, group: WeightGroupId, tensor: TensorId) -> Option<&DeviceTensorBuffer> {
        self.groups
            .get(&group)
            .and_then(|stored| stored.tensor(tensor))
    }

    #[must_use]
    pub(crate) const fn generation(&self) -> u64 {
        self.generation
    }

    #[must_use]
    pub(crate) fn resident_groups(&self) -> Vec<WeightGroupId> {
        self.groups.keys().copied().collect()
    }
}

struct CommittedTotals {
    allocation_bytes: u64,
    tensor_bytes: u64,
    next_resident: u64,
}

#[cfg(test)]
mod tests;

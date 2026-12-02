use std::collections::BTreeMap;

use atlas_backend::{DeviceAllocation, DeviceAllocationView, DeviceAllocationViewMut, DeviceId};
use atlas_core::{KvCacheId, StoredDType};

use crate::{KvCacheStoreError, KvCacheViewError};
mod commit_failure;
mod extension;
mod key_value;
mod lifecycle;
mod planes;
mod validation;

pub(crate) use self::planes::KvPlane;

pub use self::commit_failure::KvCacheCommitFailure;

const ELEMENT_BYTES: u64 = 4;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct KvCacheStoreCapacity(u64);

impl KvCacheStoreCapacity {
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
pub enum KvCacheRole {
    Key,
    Value,
    KeyValue,
    KeyAndValuePlanes,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum KvCacheGeometryFactor {
    SequenceCapacity,
    Heads,
    HeadDimension,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct KvCacheGeometry {
    layer: u32,
    role: KvCacheRole,
    sequence_capacity_rows: u64,
    heads: u64,
    head_dim: u64,
    logical_dtype: StoredDType,
}

impl KvCacheGeometry {
    #[must_use]
    pub const fn new(
        layer: u32,
        role: KvCacheRole,
        sequence_capacity_rows: u64,
        heads: u64,
        head_dim: u64,
        logical_dtype: StoredDType,
    ) -> Self {
        Self {
            layer,
            role,
            sequence_capacity_rows,
            heads,
            head_dim,
            logical_dtype,
        }
    }

    #[must_use]
    pub const fn layer(self) -> u32 {
        self.layer
    }

    #[must_use]
    pub const fn role(self) -> KvCacheRole {
        self.role
    }

    #[must_use]
    pub const fn sequence_capacity_rows(self) -> u64 {
        self.sequence_capacity_rows
    }

    #[must_use]
    pub const fn heads(self) -> u64 {
        self.heads
    }

    #[must_use]
    pub const fn head_dim(self) -> u64 {
        self.head_dim
    }

    #[must_use]
    pub const fn logical_dtype(self) -> StoredDType {
        self.logical_dtype
    }

    const fn require_nonzero(self) -> Result<(), KvCacheStoreError> {
        if self.sequence_capacity_rows == 0 {
            return Err(KvCacheStoreError::ZeroGeometry {
                factor: KvCacheGeometryFactor::SequenceCapacity,
            });
        }
        if self.heads == 0 {
            return Err(KvCacheStoreError::ZeroGeometry {
                factor: KvCacheGeometryFactor::Heads,
            });
        }
        if self.head_dim == 0 {
            return Err(KvCacheStoreError::ZeroGeometry {
                factor: KvCacheGeometryFactor::HeadDimension,
            });
        }
        Ok(())
    }

    pub fn row_bytes(self) -> Result<u64, KvCacheStoreError> {
        match self.require_nonzero() {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        match self
            .heads
            .checked_mul(self.head_dim)
            .and_then(|elements| elements.checked_mul(ELEMENT_BYTES))
        {
            Some(value) => Ok(value),
            None => Err(KvCacheStoreError::GeometryOverflow),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DeviceKvCacheSpan {
    allocation_index: usize,
    offset: u64,
    length: u64,
}

impl DeviceKvCacheSpan {
    #[must_use]
    pub const fn new(allocation_index: usize, offset: u64, length: u64) -> Self {
        Self {
            allocation_index,
            offset,
            length,
        }
    }

    #[must_use]
    pub const fn allocation_index(self) -> usize {
        self.allocation_index
    }

    #[must_use]
    pub const fn offset(self) -> u64 {
        self.offset
    }

    #[must_use]
    pub const fn length(self) -> u64 {
        self.length
    }
}

pub struct OwnedKvCacheAllocation<A> {
    allocation: A,
    byte_len: u64,
}

impl<A> OwnedKvCacheAllocation<A> {
    /// Raw device allocation: crate-internal so a caller cannot build a view
    /// past a cache's committed length.
    pub(crate) const fn allocation(&self) -> &A {
        &self.allocation
    }

    #[must_use]
    pub const fn byte_len(&self) -> u64 {
        self.byte_len
    }

    pub(crate) const fn allocation_mut(&mut self) -> &mut A {
        &mut self.allocation
    }
}

pub struct StagedKvCache<A> {
    id: KvCacheId,
    geometry: KvCacheGeometry,
    device: DeviceId,
    span: DeviceKvCacheSpan,
    allocations: Vec<OwnedKvCacheAllocation<A>>,
}

impl<A> StagedKvCache<A> {
    #[must_use]
    pub const fn new(
        id: KvCacheId,
        geometry: KvCacheGeometry,
        device: DeviceId,
        span: DeviceKvCacheSpan,
    ) -> Self {
        Self {
            id,
            geometry,
            device,
            span,
            allocations: Vec::new(),
        }
    }

    pub fn push_allocation(&mut self, allocation: A, byte_len: u64) -> usize {
        let index = self.allocations.len();
        self.allocations.push(OwnedKvCacheAllocation {
            allocation,
            byte_len,
        });
        index
    }

    #[must_use]
    pub fn allocations(&self) -> &[OwnedKvCacheAllocation<A>] {
        &self.allocations
    }

    pub(crate) fn into_allocations(self) -> Vec<OwnedKvCacheAllocation<A>> {
        self.allocations
    }
}

pub struct DeviceKvCache<A> {
    id: KvCacheId,
    geometry: KvCacheGeometry,
    device: DeviceId,
    span: DeviceKvCacheSpan,
    committed_rows: u64,
    allocations: Vec<OwnedKvCacheAllocation<A>>,
    allocation_bytes: u64,
}

impl<A> DeviceKvCache<A> {
    #[must_use]
    pub const fn id(&self) -> KvCacheId {
        self.id
    }

    #[must_use]
    pub const fn geometry(&self) -> KvCacheGeometry {
        self.geometry
    }

    #[must_use]
    pub const fn device_id(&self) -> DeviceId {
        self.device
    }

    #[must_use]
    pub const fn span(&self) -> DeviceKvCacheSpan {
        self.span
    }

    #[must_use]
    pub const fn committed_rows(&self) -> u64 {
        self.committed_rows
    }

    /// Raw allocations: crate-internal, see `OwnedKvCacheAllocation::allocation`.
    pub(crate) fn allocations(&self) -> &[OwnedKvCacheAllocation<A>] {
        &self.allocations
    }

    #[must_use]
    pub fn allocation_count(&self) -> usize {
        self.allocations.len()
    }

    #[must_use]
    pub const fn allocation_bytes(&self) -> u64 {
        self.allocation_bytes
    }

    pub(crate) fn into_allocations(self) -> Vec<OwnedKvCacheAllocation<A>> {
        self.allocations
    }
}

pub struct KvCacheRowsView<'a, A: DeviceAllocation> {
    view: DeviceAllocationView<'a, A>,
    rows: u64,
}

impl<'a, A: DeviceAllocation> KvCacheRowsView<'a, A> {
    #[must_use]
    pub fn into_view(self) -> DeviceAllocationView<'a, A> {
        self.view
    }

    #[must_use]
    pub const fn view(&self) -> &DeviceAllocationView<'a, A> {
        &self.view
    }

    #[must_use]
    pub const fn rows(&self) -> u64 {
        self.rows
    }
}

pub struct KvCacheExtensionViewMut<'a, A: DeviceAllocation> {
    view: DeviceAllocationViewMut<'a, A>,
    first_row: u64,
    rows: u64,
}

impl<'a, A: DeviceAllocation> KvCacheExtensionViewMut<'a, A> {
    #[must_use]
    pub fn into_view(self) -> DeviceAllocationViewMut<'a, A> {
        self.view
    }

    #[must_use]
    pub const fn view(&self) -> &DeviceAllocationViewMut<'a, A> {
        &self.view
    }

    #[must_use]
    pub const fn first_row(&self) -> u64 {
        self.first_row
    }

    #[must_use]
    pub const fn rows(&self) -> u64 {
        self.rows
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct KvCacheExtension {
    id: KvCacheId,
    first_row: u64,
    rows: u64,
}

impl KvCacheExtension {
    #[must_use]
    pub const fn id(self) -> KvCacheId {
        self.id
    }

    #[must_use]
    pub const fn first_row(self) -> u64 {
        self.first_row
    }

    #[must_use]
    pub const fn rows(self) -> u64 {
        self.rows
    }
}

#[derive(Clone, Copy)]
struct KvCacheReservation {
    id: KvCacheId,
    geometry: KvCacheGeometry,
    bytes: u64,
}

pub struct KvCacheStore<A> {
    device: DeviceId,
    capacity: KvCacheStoreCapacity,
    resident_bytes: u64,
    quarantined_bytes: u64,
    reservation: Option<KvCacheReservation>,
    extensions: BTreeMap<KvCacheId, KvCacheExtension>,
    next_id: u64,
    caches: BTreeMap<KvCacheId, DeviceKvCache<A>>,
    #[cfg(test)]
    fail_next_commit_extension: bool,
}

impl<A: DeviceAllocation> KvCacheStore<A> {
    #[must_use]
    pub fn new(capacity: KvCacheStoreCapacity, device: DeviceId) -> Self {
        Self {
            device,
            capacity,
            resident_bytes: 0,
            quarantined_bytes: 0,
            reservation: None,
            extensions: BTreeMap::new(),
            next_id: 0,
            caches: BTreeMap::new(),
            #[cfg(test)]
            fail_next_commit_extension: false,
        }
    }

    #[must_use]
    pub const fn capacity(&self) -> KvCacheStoreCapacity {
        self.capacity
    }

    #[must_use]
    pub const fn resident_bytes(&self) -> u64 {
        self.resident_bytes
    }

    #[must_use]
    pub const fn reserved_bytes(&self) -> u64 {
        match self.reservation {
            Some(value) => value.bytes,
            None => 0,
        }
    }

    #[must_use]
    pub const fn quarantined_bytes(&self) -> u64 {
        self.quarantined_bytes
    }

    #[must_use]
    pub const fn available_bytes(&self) -> u64 {
        let used = match self.resident_bytes.checked_add(self.reserved_bytes()) {
            Some(value) => value.checked_add(self.quarantined_bytes),
            None => None,
        };
        match used {
            Some(used) if used < self.capacity.bytes() => self.capacity.bytes() - used,
            _ => 0,
        }
    }

    #[must_use]
    pub fn cache(&self, id: KvCacheId) -> Option<&DeviceKvCache<A>> {
        self.caches.get(&id)
    }

    #[must_use]
    pub fn resident_ids(&self) -> Vec<KvCacheId> {
        self.caches.keys().copied().collect()
    }

    /// Withholds bytes whose release could not be confirmed. May push the
    /// store past its capacity, which then admits nothing; refused without a
    /// state change only if the byte accounting would overflow.
    pub(crate) fn quarantine_bytes(&mut self, bytes: u64) -> Result<(), KvCacheStoreError> {
        match self
            .resident_bytes
            .checked_add(self.reserved_bytes())
            .and_then(|value| value.checked_add(self.quarantined_bytes))
            .and_then(|value| value.checked_add(bytes))
        {
            Some(_) => {}
            None => return Err(KvCacheStoreError::QuarantineOverflow),
        }
        match self.quarantined_bytes.checked_add(bytes) {
            Some(value) => {
                self.quarantined_bytes = value;
                Ok(())
            }
            None => Err(KvCacheStoreError::QuarantineOverflow),
        }
    }
}

#[cfg(test)]
mod key_value_tests;
#[cfg(test)]
mod tests;

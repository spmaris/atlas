use std::collections::BTreeMap;

use atlas_backend::{DeviceAllocation, DeviceAllocationView, DeviceId};
use atlas_core::{ActivationId, StoredDType};

use crate::{ActivationRowsViewError, ActivationStoreError};
mod lifecycle;
mod validation;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ActivationStoreCapacity(u64);

impl ActivationStoreCapacity {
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
pub struct DeviceActivationSpan {
    allocation_index: usize,
    offset: u64,
    length: u64,
}

impl DeviceActivationSpan {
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

pub struct OwnedActivationAllocation<A> {
    allocation: A,
    byte_len: u64,
}

impl<A> OwnedActivationAllocation<A> {
    #[must_use]
    pub const fn allocation(&self) -> &A {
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

pub struct StagedDeviceActivation<A> {
    id: ActivationId,
    logical_dtype: StoredDType,
    shape: Vec<u64>,
    byte_len: u64,
    device: DeviceId,
    span: DeviceActivationSpan,
    allocations: Vec<OwnedActivationAllocation<A>>,
}

impl<A> StagedDeviceActivation<A> {
    #[must_use]
    pub const fn new(
        id: ActivationId,
        logical_dtype: StoredDType,
        shape: Vec<u64>,
        byte_len: u64,
        device: DeviceId,
        span: DeviceActivationSpan,
    ) -> Self {
        Self {
            id,
            logical_dtype,
            shape,
            byte_len,
            device,
            span,
            allocations: Vec::new(),
        }
    }

    pub fn push_allocation(&mut self, allocation: A, byte_len: u64) -> usize {
        let index = self.allocations.len();
        self.allocations.push(OwnedActivationAllocation {
            allocation,
            byte_len,
        });
        index
    }

    #[must_use]
    pub fn allocations(&self) -> &[OwnedActivationAllocation<A>] {
        &self.allocations
    }

    pub(crate) fn allocation_mut(&mut self, index: usize) -> Option<&mut A> {
        self.allocations
            .get_mut(index)
            .map(OwnedActivationAllocation::allocation_mut)
    }

    pub(crate) fn into_allocations(self) -> Vec<OwnedActivationAllocation<A>> {
        self.allocations
    }
}

pub struct DeviceActivation<A> {
    id: ActivationId,
    logical_dtype: StoredDType,
    shape: Vec<u64>,
    byte_len: u64,
    device: DeviceId,
    span: DeviceActivationSpan,
    allocations: Vec<OwnedActivationAllocation<A>>,
    allocation_bytes: u64,
}

impl<A> DeviceActivation<A> {
    #[must_use]
    pub const fn id(&self) -> ActivationId {
        self.id
    }

    #[must_use]
    pub const fn logical_dtype(&self) -> StoredDType {
        self.logical_dtype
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
        self.device
    }

    #[must_use]
    pub const fn span(&self) -> DeviceActivationSpan {
        self.span
    }

    #[must_use]
    pub fn allocations(&self) -> &[OwnedActivationAllocation<A>] {
        &self.allocations
    }

    pub(crate) fn into_allocations(self) -> Vec<OwnedActivationAllocation<A>> {
        self.allocations
    }
}

pub struct ActivationRowsView<'a, A: DeviceAllocation> {
    view: DeviceAllocationView<'a, A>,
    rows: u64,
    width: u64,
}

impl<'a, A: DeviceAllocation> ActivationRowsView<'a, A> {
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

    #[must_use]
    pub const fn width(&self) -> u64 {
        self.width
    }
}

#[derive(Clone, Copy)]
struct ActivationReservation {
    id: ActivationId,
    bytes: u64,
}

pub struct ActivationStoreCommitFailure<A> {
    error: ActivationStoreError,
    staged: StagedDeviceActivation<A>,
}

impl<A> std::fmt::Debug for ActivationStoreCommitFailure<A> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ActivationStoreCommitFailure")
            .field("error", &self.error)
            .finish_non_exhaustive()
    }
}

impl<A> ActivationStoreCommitFailure<A> {
    #[must_use]
    pub const fn error(&self) -> &ActivationStoreError {
        &self.error
    }

    #[must_use]
    pub const fn staged(&self) -> &StagedDeviceActivation<A> {
        &self.staged
    }

    pub(crate) fn into_parts(self) -> (ActivationStoreError, StagedDeviceActivation<A>) {
        (self.error, self.staged)
    }
}

pub struct DeviceActivationStore<A> {
    device: DeviceId,
    capacity: ActivationStoreCapacity,
    resident_bytes: u64,
    quarantined_bytes: u64,
    retiring_bytes: u64,
    reservation: Option<ActivationReservation>,
    next_id: u64,
    activations: BTreeMap<ActivationId, DeviceActivation<A>>,
    #[cfg(test)]
    fail_next_commit: Option<u64>,
}

impl<A: DeviceAllocation> DeviceActivationStore<A> {
    #[must_use]
    pub fn new(capacity: ActivationStoreCapacity, device: DeviceId) -> Self {
        Self {
            device,
            capacity,
            resident_bytes: 0,
            quarantined_bytes: 0,
            retiring_bytes: 0,
            reservation: None,
            next_id: 0,
            activations: BTreeMap::new(),
            #[cfg(test)]
            fail_next_commit: None,
        }
    }

    #[must_use]
    pub const fn capacity(&self) -> ActivationStoreCapacity {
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
    pub const fn retiring_bytes(&self) -> u64 {
        self.retiring_bytes
    }

    #[must_use]
    pub const fn available_bytes(&self) -> u64 {
        self.capacity.bytes().saturating_sub(
            self.resident_bytes
                .saturating_add(self.reserved_bytes())
                .saturating_add(self.quarantined_bytes)
                .saturating_add(self.retiring_bytes),
        )
    }

    #[must_use]
    pub fn activation(&self, id: ActivationId) -> Option<&DeviceActivation<A>> {
        self.activations.get(&id)
    }

    pub fn rows_view(
        &self,
        id: ActivationId,
    ) -> Result<ActivationRowsView<'_, A>, ActivationRowsViewError> {
        let activation = match self.activations.get(&id) {
            Some(value) => value,
            None => return Err(ActivationRowsViewError::UnknownActivation { id }),
        };
        if activation.logical_dtype != StoredDType::F32 {
            return Err(ActivationRowsViewError::LogicalDType {
                actual: activation.logical_dtype,
            });
        }
        if activation.shape.len() != 2 || activation.shape[0] == 0 || activation.shape[1] == 0 {
            return Err(ActivationRowsViewError::Shape {
                actual: activation.shape.clone(),
            });
        }
        let rows = activation.shape[0];
        let width = activation.shape[1];
        let expected_bytes = match rows
            .checked_mul(width)
            .and_then(|elements| elements.checked_mul(4))
        {
            Some(value) => value,
            None => return Err(ActivationRowsViewError::ShapeByteOverflow),
        };
        if activation.byte_len != expected_bytes {
            return Err(ActivationRowsViewError::LogicalByteMismatch {
                expected: expected_bytes,
                actual: activation.byte_len,
            });
        }
        let span = activation.span;
        if span.length != expected_bytes {
            return Err(ActivationRowsViewError::SpanLengthMismatch {
                expected: expected_bytes,
                actual: span.length,
            });
        }
        let owned = match activation.allocations.get(span.allocation_index) {
            Some(value) => value,
            None => {
                return Err(ActivationRowsViewError::MissingAllocation {
                    index: span.allocation_index,
                });
            }
        };
        if owned.byte_len != owned.allocation.byte_len() {
            return Err(ActivationRowsViewError::AllocationByteMismatch {
                expected: owned.byte_len,
                actual: owned.allocation.byte_len(),
            });
        }
        if activation.device != self.device {
            return Err(ActivationRowsViewError::DeviceMismatch {
                expected: self.device,
                actual: activation.device,
            });
        }
        let view = match DeviceAllocationView::new(&owned.allocation, span.offset, span.length) {
            Ok(value) => value,
            Err(source) => return Err(ActivationRowsViewError::View(source)),
        };
        if view.device_id() != self.device {
            return Err(ActivationRowsViewError::ViewDeviceMismatch {
                expected: self.device,
                actual: view.device_id(),
            });
        }
        if !view.offset().is_multiple_of(4) {
            return Err(ActivationRowsViewError::MisalignedOffset {
                offset: view.offset(),
            });
        }
        Ok(ActivationRowsView { view, rows, width })
    }

    #[must_use]
    pub(crate) fn resident_ids(&self) -> Vec<ActivationId> {
        self.activations.keys().copied().collect()
    }

    pub fn quarantine_bytes(&mut self, bytes: u64) -> Result<(), ActivationStoreError> {
        match self.quarantined_bytes.checked_add(bytes) {
            Some(value) => {
                self.quarantined_bytes = value;
                Ok(())
            }
            None => Err(ActivationStoreError::QuarantineOverflow),
        }
    }

    /// Counts bytes of an already removed activation against capacity until
    /// `release_retiring_bytes` is called.
    pub fn retire_bytes(&mut self, bytes: u64) -> Result<(), ActivationStoreError> {
        match self.retiring_bytes.checked_add(bytes) {
            Some(value) => {
                self.retiring_bytes = value;
                Ok(())
            }
            None => Err(ActivationStoreError::AccountingOverflow),
        }
    }

    pub fn release_retiring_bytes(&mut self, bytes: u64) -> Result<(), ActivationStoreError> {
        match self.retiring_bytes.checked_sub(bytes) {
            Some(value) => {
                self.retiring_bytes = value;
                Ok(())
            }
            None => Err(ActivationStoreError::AccountingOverflow),
        }
    }

    #[cfg(test)]
    pub(crate) fn force_quarantined_bytes_for_test(&mut self, bytes: u64) {
        self.quarantined_bytes = bytes;
    }

    #[cfg(test)]
    pub(crate) fn force_reservation_id_for_test(&mut self, id: ActivationId) {
        if let Some(reservation) = self.reservation.as_mut() {
            reservation.id = id;
        }
    }
}

#[cfg(test)]
mod tests;

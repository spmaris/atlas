use std::collections::BTreeMap;

use atlas_backends::{DeviceAllocation, DeviceAllocationView, DeviceId};
use atlas_core::{ActivationId, StoredDType};

use crate::{ActivationRowsViewError, ActivationStoreError};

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
    pub const fn available_bytes(&self) -> u64 {
        self.capacity.bytes().saturating_sub(
            self.resident_bytes
                .saturating_add(self.reserved_bytes())
                .saturating_add(self.quarantined_bytes),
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

    fn validate_staged(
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

    pub fn quarantine_bytes(&mut self, bytes: u64) -> Result<(), ActivationStoreError> {
        match self.quarantined_bytes.checked_add(bytes) {
            Some(value) => {
                self.quarantined_bytes = value;
                Ok(())
            }
            None => Err(ActivationStoreError::QuarantineOverflow),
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
mod tests {
    use atlas_backends::{BackendKind, DeviceAllocation, DeviceId};
    use atlas_core::StoredDType;

    use super::{
        ActivationReservation, ActivationStoreCapacity, DeviceActivationSpan,
        DeviceActivationStore, StagedDeviceActivation,
    };
    use crate::{ActivationRowsViewError, ActivationStoreError};

    struct TestAllocation {
        device: DeviceId,
        bytes: u64,
    }

    impl DeviceAllocation for TestAllocation {
        fn device_id(&self) -> DeviceId {
            self.device
        }

        fn byte_len(&self) -> u64 {
            self.bytes
        }

        fn is_released(&self) -> bool {
            false
        }
    }

    #[test]
    fn commit_accounting_overflow_cannot_publish_or_consume_staged_ownership() {
        let device = DeviceId::new(BackendKind::Cpu, 0);
        let mut store = DeviceActivationStore::new(ActivationStoreCapacity::new(u64::MAX), device);
        let activation = atlas_core::ActivationId::new(1);
        store.resident_bytes = u64::MAX - 4;
        store.reservation = Some(ActivationReservation {
            id: activation,
            bytes: 8,
        });
        let mut staged = StagedDeviceActivation::new(
            activation,
            StoredDType::F32,
            vec![1, 2],
            8,
            device,
            DeviceActivationSpan::new(0, 0, 8),
        );
        staged.push_allocation(TestAllocation { device, bytes: 8 }, 8);

        let failure = match store.commit(activation, staged) {
            Ok(()) => panic!("overflowing activation was published"),
            Err(value) => value,
        };

        assert!(matches!(
            failure.error(),
            ActivationStoreError::AccountingOverflow
        ));
        assert_eq!(failure.staged().allocations().len(), 1);
        assert!(store.activation(activation).is_none());
        assert_eq!(store.resident_bytes(), u64::MAX - 4);
        assert_eq!(store.reserved_bytes(), 8);
    }

    fn other_device() -> DeviceId {
        DeviceId::new(BackendKind::Cpu, 1)
    }

    /// Commits a valid F32 `[2, 2]` activation (16 bytes) into a 24-byte
    /// allocation at `offset`.
    fn committed_at(
        store: &mut DeviceActivationStore<TestAllocation>,
        device: DeviceId,
        offset: u64,
    ) -> atlas_core::ActivationId {
        let id = match store.reserve(24) {
            Ok(value) => value,
            Err(error) => panic!("reserve failed: {error:?}"),
        };
        let mut staged = StagedDeviceActivation::new(
            id,
            StoredDType::F32,
            vec![2, 2],
            16,
            device,
            DeviceActivationSpan::new(0, offset, 16),
        );
        staged.push_allocation(TestAllocation { device, bytes: 24 }, 24);
        match store.commit(id, staged) {
            Ok(()) => id,
            Err(failure) => panic!("commit failed: {:?}", failure.error()),
        }
    }

    fn fixture() -> (
        DeviceId,
        DeviceActivationStore<TestAllocation>,
        atlas_core::ActivationId,
    ) {
        let device = DeviceId::new(BackendKind::Cpu, 0);
        let mut store = DeviceActivationStore::new(ActivationStoreCapacity::new(64), device);
        let id = committed_at(&mut store, device, 0);
        (device, store, id)
    }

    fn rows_error(
        store: &DeviceActivationStore<TestAllocation>,
        id: atlas_core::ActivationId,
    ) -> ActivationRowsViewError {
        match store.rows_view(id) {
            Ok(_) => panic!("rows_view accepted an activation that violates an invariant"),
            Err(error) => error,
        }
    }

    fn tamper(
        store: &mut DeviceActivationStore<TestAllocation>,
        id: atlas_core::ActivationId,
    ) -> &mut super::DeviceActivation<TestAllocation> {
        match store.activations.get_mut(&id) {
            Some(value) => value,
            None => panic!("activation is not resident"),
        }
    }

    #[test]
    fn rows_view_accepts_a_valid_multi_row_activation() {
        let (_, store, id) = fixture();
        let view = match store.rows_view(id) {
            Ok(value) => value,
            Err(error) => panic!("valid activation refused: {error:?}"),
        };
        assert_eq!(
            (view.rows(), view.width(), view.view().length()),
            (2, 2, 16)
        );
    }

    #[test]
    fn rows_view_rejects_non_f32_dtype() {
        let (_, mut store, id) = fixture();
        tamper(&mut store, id).logical_dtype = StoredDType::Bf16;
        assert!(matches!(
            rows_error(&store, id),
            ActivationRowsViewError::LogicalDType {
                actual: StoredDType::Bf16
            }
        ));
    }

    #[test]
    fn rows_view_rejects_bad_rank_zero_rows_and_zero_width() {
        for shape in [vec![2, 2, 1], vec![0, 2], vec![2, 0]] {
            let (_, mut store, id) = fixture();
            tamper(&mut store, id).shape = shape.clone();
            assert!(
                matches!(rows_error(&store, id), ActivationRowsViewError::Shape { actual } if actual == shape)
            );
        }
    }

    #[test]
    fn rows_view_rejects_checked_byte_overflow() {
        for shape in [vec![1 << 62, 2], vec![1 << 61, 2]] {
            let (_, mut store, id) = fixture();
            tamper(&mut store, id).shape = shape;
            assert!(matches!(
                rows_error(&store, id),
                ActivationRowsViewError::ShapeByteOverflow
            ));
        }
    }

    #[test]
    fn rows_view_rejects_logical_byte_length_disagreement() {
        let (_, mut store, id) = fixture();
        tamper(&mut store, id).byte_len = 8;
        assert!(matches!(
            rows_error(&store, id),
            ActivationRowsViewError::LogicalByteMismatch {
                expected: 16,
                actual: 8
            }
        ));
    }

    #[test]
    fn rows_view_rejects_span_length_disagreement() {
        let (_, mut store, id) = fixture();
        tamper(&mut store, id).span = DeviceActivationSpan::new(0, 0, 8);
        assert!(matches!(
            rows_error(&store, id),
            ActivationRowsViewError::SpanLengthMismatch {
                expected: 16,
                actual: 8
            }
        ));
    }

    #[test]
    fn rows_view_rejects_missing_allocation() {
        let (_, mut store, id) = fixture();
        tamper(&mut store, id).span = DeviceActivationSpan::new(3, 0, 16);
        assert!(matches!(
            rows_error(&store, id),
            ActivationRowsViewError::MissingAllocation { index: 3 }
        ));
    }

    #[test]
    fn rows_view_rejects_allocation_byte_length_disagreement() {
        let (_, mut store, id) = fixture();
        tamper(&mut store, id).allocations[0].byte_len = 32;
        assert!(matches!(
            rows_error(&store, id),
            ActivationRowsViewError::AllocationByteMismatch {
                expected: 32,
                actual: 24
            }
        ));
    }

    #[test]
    fn rows_view_rejects_activation_on_another_device() {
        let (device, mut store, id) = fixture();
        tamper(&mut store, id).device = other_device();
        assert!(matches!(
            rows_error(&store, id),
            ActivationRowsViewError::DeviceMismatch { expected, actual }
                if expected == device && actual == other_device()
        ));
    }

    #[test]
    fn rows_view_rejects_allocation_on_another_device() {
        let (device, mut store, id) = fixture();
        tamper(&mut store, id).allocations[0].allocation.device = other_device();
        assert!(matches!(
            rows_error(&store, id),
            ActivationRowsViewError::ViewDeviceMismatch { expected, actual }
                if expected == device && actual == other_device()
        ));
    }

    #[test]
    fn rows_view_rejects_misaligned_span_offset() {
        let device = DeviceId::new(BackendKind::Cpu, 0);
        let mut store = DeviceActivationStore::new(ActivationStoreCapacity::new(64), device);
        let id = committed_at(&mut store, device, 2);
        assert!(matches!(
            rows_error(&store, id),
            ActivationRowsViewError::MisalignedOffset { offset: 2 }
        ));
    }

    #[test]
    fn rows_view_preserves_the_backend_error_as_source() {
        let (_, mut store, id) = fixture();
        tamper(&mut store, id).span = DeviceActivationSpan::new(0, 100, 16);
        let error = rows_error(&store, id);
        assert!(matches!(error, ActivationRowsViewError::View(_)));
        assert!(std::error::Error::source(&error).is_some());
    }
}

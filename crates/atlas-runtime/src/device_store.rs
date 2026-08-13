use std::collections::{BTreeMap, BTreeSet};

use atlas_backends::{DeviceAllocation, DeviceId};
use atlas_core::{StoredDType, TensorId, TensorRole, WeightGroupId};

use crate::DeviceStoreError;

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
    #[must_use]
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
    error: DeviceStoreError,
    staged: StagedDeviceWeightGroup<A>,
}

impl<A> DeviceStoreCommitFailure<A> {
    #[must_use]
    pub const fn error(&self) -> &DeviceStoreError {
        &self.error
    }

    #[must_use]
    pub const fn staged(&self) -> &StagedDeviceWeightGroup<A> {
        &self.staged
    }

    pub(crate) fn into_parts(self) -> (DeviceStoreError, StagedDeviceWeightGroup<A>) {
        (self.error, self.staged)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct DeviceReservation {
    group: WeightGroupId,
    bytes: u64,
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

    #[must_use]
    pub const fn reserved_bytes(&self) -> u64 {
        match self.reservation {
            Some(reservation) => reservation.bytes,
            None => 0,
        }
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
            .saturating_add(self.quarantined_bytes);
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
    pub(crate) fn resident_groups(&self) -> Vec<WeightGroupId> {
        self.groups.keys().copied().collect()
    }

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
        let used = match committed.checked_add(bytes) {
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
        self.reservation = Some(DeviceReservation { group, bytes });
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
            Err(error) => Err(DeviceStoreCommitFailure { error, staged }),
        }
    }

    fn validate_staged_group(
        &self,
        group: WeightGroupId,
        expected_tensors: &BTreeSet<TensorId>,
        expected_tensor_bytes: u64,
        staged: &StagedDeviceWeightGroup<A>,
    ) -> Result<CommittedTotals, DeviceStoreError> {
        if staged.group_id != group {
            return Err(DeviceStoreError::StagedGroupMismatch {
                requested_group: group,
                staged_group: staged.group_id,
            });
        }
        let reservation = match self.reservation {
            Some(value) if value.group == group => value,
            Some(value) => {
                return Err(DeviceStoreError::ReservationGroupMismatch {
                    requested_group: group,
                    active_group: value.group,
                });
            }
            None => return Err(DeviceStoreError::MissingReservation { group }),
        };
        if self.groups.contains_key(&group) {
            return Err(DeviceStoreError::GroupAlreadyResident { group });
        }

        // Allocation totals are derived from the allocations themselves, never
        // from the tensor count.
        let mut allocation_bytes = 0_u64;
        let device = self.device;
        for (index, owned) in staged.allocations.iter().enumerate() {
            if owned.allocation.is_released() {
                return Err(DeviceStoreError::AllocationReleased { group, index });
            }
            let actual_device = owned.allocation.device_id();
            if actual_device != device {
                return Err(DeviceStoreError::AllocationDeviceMismatch {
                    group,
                    index,
                    expected: device,
                    actual: actual_device,
                });
            }
            let actual = owned.allocation.byte_len();
            if actual != owned.byte_len {
                return Err(DeviceStoreError::AllocationByteMismatch {
                    group,
                    index,
                    expected: owned.byte_len,
                    actual,
                });
            }
            allocation_bytes = match allocation_bytes.checked_add(owned.byte_len) {
                Some(value) => value,
                None => return Err(DeviceStoreError::GroupByteOverflow { group }),
            };
        }
        if staged.allocations.is_empty() {
            return Err(DeviceStoreError::GroupHasNoAllocations { group });
        }
        if allocation_bytes != reservation.bytes {
            return Err(DeviceStoreError::ReservationByteMismatch {
                group,
                reserved: reservation.bytes,
                staged: allocation_bytes,
            });
        }

        let mut seen = BTreeSet::new();
        let mut tensor_bytes = 0_u64;
        // Spans are collected per allocation so that tensors sharing one
        // allocation can be checked for overlap after their individual bounds
        // are known to be valid.
        let mut spans_by_allocation = BTreeMap::<usize, Vec<(u64, u64, TensorId)>>::new();
        for tensor in &staged.tensors {
            if !seen.insert(tensor.tensor_id) {
                return Err(DeviceStoreError::DuplicateTensor {
                    group,
                    tensor: tensor.tensor_id,
                });
            }
            if tensor.device_id != device {
                return Err(DeviceStoreError::TensorDeviceMismatch {
                    group,
                    tensor: tensor.tensor_id,
                    expected: device,
                    actual: tensor.device_id,
                });
            }
            let owned = match staged.allocations.get(tensor.span.allocation_index) {
                Some(value) => value,
                None => {
                    return Err(DeviceStoreError::MissingAllocation {
                        group,
                        tensor: tensor.tensor_id,
                        allocation_index: tensor.span.allocation_index,
                    });
                }
            };
            if tensor.span.length != tensor.byte_len {
                return Err(DeviceStoreError::SpanLengthMismatch {
                    group,
                    tensor: tensor.tensor_id,
                    expected: tensor.byte_len,
                    actual: tensor.span.length,
                });
            }
            let end = match tensor.span.offset.checked_add(tensor.span.length) {
                Some(value) => value,
                None => {
                    return Err(DeviceStoreError::SpanOverflow {
                        group,
                        tensor: tensor.tensor_id,
                        offset: tensor.span.offset,
                        length: tensor.span.length,
                    });
                }
            };
            if end > owned.byte_len {
                return Err(DeviceStoreError::SpanOutOfBounds {
                    group,
                    tensor: tensor.tensor_id,
                    offset: tensor.span.offset,
                    length: tensor.span.length,
                    allocation_bytes: owned.byte_len,
                });
            }
            spans_by_allocation
                .entry(tensor.span.allocation_index)
                .or_default()
                .push((tensor.span.offset, end, tensor.tensor_id));
            tensor_bytes = match tensor_bytes.checked_add(tensor.byte_len) {
                Some(value) => value,
                None => return Err(DeviceStoreError::GroupByteOverflow { group }),
            };
        }
        for (allocation_index, mut spans) in spans_by_allocation {
            spans.sort_by_key(|(start, end, _)| (*start, *end));
            let mut highest_end = 0_u64;
            let mut highest_tensor: Option<TensorId> = None;
            for (start, end, tensor) in spans {
                if let Some(previous) = highest_tensor
                    && start < highest_end
                {
                    return Err(DeviceStoreError::OverlappingSpans {
                        group,
                        allocation_index,
                        first: previous,
                        second: tensor,
                    });
                }
                if highest_tensor.is_none() || end > highest_end {
                    highest_end = end;
                    highest_tensor = Some(tensor);
                }
            }
        }
        if seen != *expected_tensors {
            return Err(DeviceStoreError::MembershipMismatch {
                group,
                expected: expected_tensors.len(),
                actual: seen.len(),
            });
        }
        if tensor_bytes != expected_tensor_bytes {
            return Err(DeviceStoreError::TensorByteMismatch {
                group,
                expected: expected_tensor_bytes,
                actual: tensor_bytes,
            });
        }
        let next_resident = match self.resident_bytes.checked_add(allocation_bytes) {
            Some(value) => value,
            None => return Err(DeviceStoreError::GroupByteOverflow { group }),
        };
        Ok(CommittedTotals {
            allocation_bytes,
            tensor_bytes,
            next_resident,
        })
    }

    pub(crate) fn validate_complete_group(
        &self,
        group: WeightGroupId,
        expected_tensors: &BTreeSet<TensorId>,
        expected_tensor_bytes: u64,
    ) -> Result<(), DeviceStoreError> {
        let stored = match self.groups.get(&group) {
            Some(value) => value,
            None => return Err(DeviceStoreError::MissingGroup { group }),
        };
        let actual: BTreeSet<TensorId> = stored.tensors.keys().copied().collect();
        if actual != *expected_tensors {
            return Err(DeviceStoreError::MembershipMismatch {
                group,
                expected: expected_tensors.len(),
                actual: actual.len(),
            });
        }
        if stored.tensor_bytes != expected_tensor_bytes {
            return Err(DeviceStoreError::TensorByteMismatch {
                group,
                expected: expected_tensor_bytes,
                actual: stored.tensor_bytes,
            });
        }
        for (index, owned) in stored.allocations.iter().enumerate() {
            if owned.allocation.is_released() {
                return Err(DeviceStoreError::AllocationReleased { group, index });
            }
        }
        Ok(())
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

struct CommittedTotals {
    allocation_bytes: u64,
    tensor_bytes: u64,
    next_resident: u64,
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use atlas_backends::{BackendKind, DeviceAllocation, DeviceId};
    use atlas_core::{StoredDType, TensorId, TensorRole, WeightGroupId};

    use crate::{
        DeviceAllocationSpan, DeviceStore, DeviceStoreCapacity, DeviceStoreError,
        DeviceTensorBuffer, StagedDeviceWeightGroup,
    };

    fn require_ok<T, E: std::fmt::Debug>(result: Result<T, E>) -> T {
        match result {
            Ok(value) => value,
            Err(error) => panic!("unexpected error: {error:?}"),
        }
    }

    fn device() -> DeviceId {
        DeviceId::new(BackendKind::Cpu, 0)
    }

    struct DummyAllocation {
        device: DeviceId,
        byte_len: u64,
        released: bool,
    }

    impl DummyAllocation {
        fn new(byte_len: u64) -> Self {
            Self {
                device: device(),
                byte_len,
                released: false,
            }
        }

        fn released(byte_len: u64) -> Self {
            Self {
                device: device(),
                byte_len,
                released: true,
            }
        }

        fn on_device(device: DeviceId, byte_len: u64) -> Self {
            Self {
                device,
                byte_len,
                released: false,
            }
        }
    }

    impl DeviceAllocation for DummyAllocation {
        fn device_id(&self) -> DeviceId {
            self.device
        }
        fn byte_len(&self) -> u64 {
            self.byte_len
        }
        fn is_released(&self) -> bool {
            self.released
        }
    }

    fn tensor_buffer(
        tensor: TensorId,
        name: &str,
        byte_len: u64,
        span: DeviceAllocationSpan,
    ) -> DeviceTensorBuffer {
        DeviceTensorBuffer {
            tensor_id: tensor,
            role: TensorRole::Weight,
            logical_name: name.to_owned(),
            stored_dtype: StoredDType::U8,
            shape: vec![byte_len],
            byte_len,
            device_id: device(),
            span,
        }
    }

    fn expected(tensors: &[TensorId]) -> BTreeSet<TensorId> {
        tensors.iter().copied().collect()
    }

    #[test]
    fn capacity_refusal_creates_no_reservation() {
        let group = WeightGroupId::new(1);
        let mut store = DeviceStore::<DummyAllocation>::new(DeviceStoreCapacity::new(4), device());

        let result = store.reserve_group(group, 5);

        assert!(matches!(
            result,
            Err(DeviceStoreError::CapacityExceeded {
                requested: 5,
                resident: 0,
                capacity: 4,
                ..
            })
        ));
        assert_eq!(store.reserved_bytes(), 0);
        assert_eq!(store.reservation_group(), None);
        assert_eq!(store.available_bytes(), 4);
        assert!(store.group(group).is_none());
    }

    #[test]
    fn reservation_counts_pending_bytes() {
        let group = WeightGroupId::new(1);
        let other = WeightGroupId::new(2);
        let mut store = DeviceStore::<DummyAllocation>::new(DeviceStoreCapacity::new(4), device());

        require_ok(store.reserve_group(group, 3));

        assert_eq!(store.reserved_bytes(), 3);
        assert_eq!(store.available_bytes(), 1);
        assert_eq!(store.reservation_group(), Some(group));
        assert_eq!(store.resident_bytes(), 0);
        assert!(matches!(
            store.reserve_group(other, 1),
            Err(DeviceStoreError::ReservationInProgress { .. })
        ));

        require_ok(store.cancel_reservation(group));

        assert_eq!(store.reserved_bytes(), 0);
        assert_eq!(store.available_bytes(), 4);
    }

    #[test]
    fn commit_rejects_duplicate_or_missing_tensors_without_publication() {
        let group = WeightGroupId::new(1);
        let first = TensorId::new(10);
        let second = TensorId::new(11);
        let mut store = DeviceStore::<DummyAllocation>::new(DeviceStoreCapacity::new(16), device());
        require_ok(store.reserve_group(group, 6));

        let mut duplicated = StagedDeviceWeightGroup::new(group);
        let index = duplicated.push_allocation(DummyAllocation::new(6), 6);
        duplicated.push_tensor(tensor_buffer(
            first,
            "first",
            3,
            DeviceAllocationSpan::new(index, 0, 3),
        ));
        duplicated.push_tensor(tensor_buffer(
            first,
            "first",
            3,
            DeviceAllocationSpan::new(index, 3, 3),
        ));

        let failure = match store.commit_group(group, &expected(&[first, second]), 6, duplicated) {
            Ok(()) => panic!("duplicate tensor was published"),
            Err(value) => value,
        };
        assert!(matches!(
            failure.error(),
            DeviceStoreError::DuplicateTensor { tensor, .. } if *tensor == first
        ));
        assert_eq!(failure.staged().allocations().len(), 1);
        assert!(store.group(group).is_none());
        assert_eq!(store.resident_bytes(), 0);
        assert_eq!(store.reserved_bytes(), 6);

        let mut incomplete = StagedDeviceWeightGroup::new(group);
        let index = incomplete.push_allocation(DummyAllocation::new(6), 6);
        incomplete.push_tensor(tensor_buffer(
            first,
            "first",
            6,
            DeviceAllocationSpan::new(index, 0, 6),
        ));

        let failure = match store.commit_group(group, &expected(&[first, second]), 6, incomplete) {
            Ok(()) => panic!("incomplete group was published"),
            Err(value) => value,
        };
        assert!(matches!(
            failure.error(),
            DeviceStoreError::MembershipMismatch {
                expected: 2,
                actual: 1,
                ..
            }
        ));
        assert!(store.group(group).is_none());
    }

    #[test]
    fn commit_rejects_allocation_byte_mismatch_without_publication() {
        let group = WeightGroupId::new(1);
        let tensor = TensorId::new(10);
        let mut store = DeviceStore::<DummyAllocation>::new(DeviceStoreCapacity::new(16), device());
        require_ok(store.reserve_group(group, 8));

        let mut mismatched = StagedDeviceWeightGroup::new(group);
        let index = mismatched.push_allocation(DummyAllocation::new(4), 8);
        mismatched.push_tensor(tensor_buffer(
            tensor,
            "weight",
            8,
            DeviceAllocationSpan::new(index, 0, 8),
        ));
        let failure = match store.commit_group(group, &expected(&[tensor]), 8, mismatched) {
            Ok(()) => panic!("mismatched allocation was published"),
            Err(value) => value,
        };
        assert!(matches!(
            failure.error(),
            DeviceStoreError::AllocationByteMismatch {
                expected: 8,
                actual: 4,
                ..
            }
        ));
        assert!(store.group(group).is_none());

        let mut under_reserved = StagedDeviceWeightGroup::new(group);
        let index = under_reserved.push_allocation(DummyAllocation::new(4), 4);
        under_reserved.push_tensor(tensor_buffer(
            tensor,
            "weight",
            4,
            DeviceAllocationSpan::new(index, 0, 4),
        ));
        let failure = match store.commit_group(group, &expected(&[tensor]), 4, under_reserved) {
            Ok(()) => panic!("under-reserved group was published"),
            Err(value) => value,
        };
        assert!(matches!(
            failure.error(),
            DeviceStoreError::ReservationByteMismatch {
                reserved: 8,
                staged: 4,
                ..
            }
        ));
        assert!(store.group(group).is_none());

        let mut dead = StagedDeviceWeightGroup::new(group);
        let index = dead.push_allocation(DummyAllocation::released(8), 8);
        dead.push_tensor(tensor_buffer(
            tensor,
            "weight",
            8,
            DeviceAllocationSpan::new(index, 0, 8),
        ));
        let failure = match store.commit_group(group, &expected(&[tensor]), 8, dead) {
            Ok(()) => panic!("released allocation was published"),
            Err(value) => value,
        };
        assert!(matches!(
            failure.error(),
            DeviceStoreError::AllocationReleased { .. }
        ));

        let mut foreign = StagedDeviceWeightGroup::new(group);
        let index = foreign.push_allocation(
            DummyAllocation::on_device(DeviceId::new(BackendKind::Rocm, 3), 8),
            8,
        );
        foreign.push_tensor(tensor_buffer(
            tensor,
            "weight",
            8,
            DeviceAllocationSpan::new(index, 0, 8),
        ));
        let failure = match store.commit_group(group, &expected(&[tensor]), 8, foreign) {
            Ok(()) => panic!("foreign allocation was published"),
            Err(value) => value,
        };
        assert!(matches!(
            failure.error(),
            DeviceStoreError::AllocationDeviceMismatch { .. }
        ));
        assert_eq!(store.resident_bytes(), 0);
    }

    #[test]
    fn commit_rejects_out_of_bounds_and_overflowing_spans() {
        let group = WeightGroupId::new(1);
        let tensor = TensorId::new(10);
        let mut store = DeviceStore::<DummyAllocation>::new(DeviceStoreCapacity::new(16), device());
        require_ok(store.reserve_group(group, 8));

        let mut out_of_bounds = StagedDeviceWeightGroup::new(group);
        let index = out_of_bounds.push_allocation(DummyAllocation::new(8), 8);
        out_of_bounds.push_tensor(tensor_buffer(
            tensor,
            "weight",
            4,
            DeviceAllocationSpan::new(index, 6, 4),
        ));
        let failure = match store.commit_group(group, &expected(&[tensor]), 4, out_of_bounds) {
            Ok(()) => panic!("out-of-bounds span was published"),
            Err(value) => value,
        };
        assert!(matches!(
            failure.error(),
            DeviceStoreError::SpanOutOfBounds {
                offset: 6,
                length: 4,
                allocation_bytes: 8,
                ..
            }
        ));

        let mut overflowing = StagedDeviceWeightGroup::new(group);
        let index = overflowing.push_allocation(DummyAllocation::new(8), 8);
        overflowing.push_tensor(tensor_buffer(
            tensor,
            "weight",
            1,
            DeviceAllocationSpan::new(index, u64::MAX, 1),
        ));
        let failure = match store.commit_group(group, &expected(&[tensor]), 1, overflowing) {
            Ok(()) => panic!("overflowing span was published"),
            Err(value) => value,
        };
        assert!(matches!(
            failure.error(),
            DeviceStoreError::SpanOverflow {
                offset: u64::MAX,
                length: 1,
                ..
            }
        ));

        let mut unknown = StagedDeviceWeightGroup::new(group);
        unknown.push_allocation(DummyAllocation::new(8), 8);
        unknown.push_tensor(tensor_buffer(
            tensor,
            "weight",
            4,
            DeviceAllocationSpan::new(5, 0, 4),
        ));
        let failure = match store.commit_group(group, &expected(&[tensor]), 4, unknown) {
            Ok(()) => panic!("unknown allocation index was published"),
            Err(value) => value,
        };
        assert!(matches!(
            failure.error(),
            DeviceStoreError::MissingAllocation {
                allocation_index: 5,
                ..
            }
        ));

        let mut inconsistent = StagedDeviceWeightGroup::new(group);
        let index = inconsistent.push_allocation(DummyAllocation::new(8), 8);
        inconsistent.push_tensor(tensor_buffer(
            tensor,
            "weight",
            4,
            DeviceAllocationSpan::new(index, 0, 3),
        ));
        let failure = match store.commit_group(group, &expected(&[tensor]), 4, inconsistent) {
            Ok(()) => panic!("inconsistent span length was published"),
            Err(value) => value,
        };
        assert!(matches!(
            failure.error(),
            DeviceStoreError::SpanLengthMismatch {
                expected: 4,
                actual: 3,
                ..
            }
        ));
        assert!(store.group(group).is_none());
        assert_eq!(store.resident_bytes(), 0);
    }

    #[test]
    fn complete_commit_moves_reserved_bytes_to_resident_atomically() {
        let group = WeightGroupId::new(1);
        let first = TensorId::new(10);
        let second = TensorId::new(11);
        let mut store = DeviceStore::<DummyAllocation>::new(DeviceStoreCapacity::new(16), device());
        require_ok(store.reserve_group(group, 8));
        let mut staged = StagedDeviceWeightGroup::new(group);
        let first_index = staged.push_allocation(DummyAllocation::new(3), 3);
        let second_index = staged.push_allocation(DummyAllocation::new(5), 5);
        staged.push_tensor(tensor_buffer(
            first,
            "first",
            3,
            DeviceAllocationSpan::new(first_index, 0, 3),
        ));
        staged.push_tensor(tensor_buffer(
            second,
            "second",
            5,
            DeviceAllocationSpan::new(second_index, 0, 5),
        ));

        match store.commit_group(group, &expected(&[first, second]), 8, staged) {
            Ok(()) => {}
            Err(failure) => panic!("unexpected commit failure: {:?}", failure.error()),
        }

        assert_eq!(store.resident_bytes(), 8);
        assert_eq!(store.reserved_bytes(), 0);
        assert_eq!(store.reservation_group(), None);
        assert_eq!(store.available_bytes(), 8);
        let stored = match store.group(group) {
            Some(value) => value,
            None => panic!("committed group is not published"),
        };
        assert_eq!(stored.group_id(), group);
        assert_eq!(stored.allocations().len(), 2);
        assert_eq!(stored.tensors().count(), 2);
        assert_eq!(stored.allocation_bytes(), 8);
        assert_eq!(stored.tensor_bytes(), 8);
        let buffer = match stored.tensor(second) {
            Some(value) => value,
            None => panic!("second tensor is missing"),
        };
        assert_eq!(buffer.span().allocation_index(), second_index);
        assert_eq!(buffer.span().offset(), 0);
        assert_eq!(buffer.span().length(), 5);
        require_ok(store.validate_complete_group(group, &expected(&[first, second]), 8));
    }

    #[test]
    fn remove_complete_group_returns_all_allocations_and_capacity() {
        let group = WeightGroupId::new(1);
        let tensor = TensorId::new(10);
        let mut store = DeviceStore::<DummyAllocation>::new(DeviceStoreCapacity::new(16), device());
        require_ok(store.reserve_group(group, 8));
        let mut staged = StagedDeviceWeightGroup::new(group);
        let index = staged.push_allocation(DummyAllocation::new(8), 8);
        staged.push_tensor(tensor_buffer(
            tensor,
            "weight",
            8,
            DeviceAllocationSpan::new(index, 0, 8),
        ));
        match store.commit_group(group, &expected(&[tensor]), 8, staged) {
            Ok(()) => {}
            Err(failure) => panic!("unexpected commit failure: {:?}", failure.error()),
        }

        let removed = require_ok(store.remove_complete_group(group, &expected(&[tensor]), 8));

        assert_eq!(removed.allocations().len(), 1);
        assert_eq!(removed.allocation_bytes(), 8);
        assert!(store.group(group).is_none());
        assert_eq!(store.resident_bytes(), 0);
        assert_eq!(store.available_bytes(), 16);
        assert!(matches!(
            store.remove_complete_group(group, &expected(&[tensor]), 8),
            Err(DeviceStoreError::MissingGroup { .. })
        ));
    }

    /// The shared-allocation contract advertises *disjoint* spans, so aliasing
    /// two tensors onto the same bytes must be refused rather than published.
    #[test]
    fn commit_rejects_overlapping_spans_in_one_allocation() {
        let group = WeightGroupId::new(1);
        let first = TensorId::new(10);
        let second = TensorId::new(11);
        let mut store = DeviceStore::<DummyAllocation>::new(DeviceStoreCapacity::new(16), device());
        require_ok(store.reserve_group(group, 8));
        let mut staged = StagedDeviceWeightGroup::new(group);
        let index = staged.push_allocation(DummyAllocation::new(8), 8);
        staged.push_tensor(tensor_buffer(
            first,
            "first",
            4,
            DeviceAllocationSpan::new(index, 0, 4),
        ));
        staged.push_tensor(tensor_buffer(
            second,
            "second",
            4,
            DeviceAllocationSpan::new(index, 2, 4),
        ));

        let failure = match store.commit_group(group, &expected(&[first, second]), 8, staged) {
            Ok(()) => panic!("overlapping spans were published"),
            Err(value) => value,
        };

        assert!(matches!(
            failure.error(),
            DeviceStoreError::OverlappingSpans {
                allocation_index: 0,
                ..
            }
        ));
        assert!(store.group(group).is_none());
        assert_eq!(store.resident_bytes(), 0);
    }

    #[test]
    fn multiple_tensors_may_share_disjoint_spans_of_one_group_allocation() {
        let group = WeightGroupId::new(1);
        let first = TensorId::new(10);
        let second = TensorId::new(11);
        let mut store = DeviceStore::<DummyAllocation>::new(DeviceStoreCapacity::new(16), device());
        require_ok(store.reserve_group(group, 8));
        let mut staged = StagedDeviceWeightGroup::new(group);
        let index = staged.push_allocation(DummyAllocation::new(8), 8);
        staged.push_tensor(tensor_buffer(
            first,
            "first",
            3,
            DeviceAllocationSpan::new(index, 0, 3),
        ));
        staged.push_tensor(tensor_buffer(
            second,
            "second",
            5,
            DeviceAllocationSpan::new(index, 3, 5),
        ));

        match store.commit_group(group, &expected(&[first, second]), 8, staged) {
            Ok(()) => {}
            Err(failure) => panic!("unexpected commit failure: {:?}", failure.error()),
        }

        let stored = match store.group(group) {
            Some(value) => value,
            None => panic!("committed group is not published"),
        };
        assert_eq!(stored.allocations().len(), 1);
        assert_eq!(stored.tensors().count(), 2);
        assert_eq!(stored.allocation_bytes(), 8);
        assert_eq!(stored.tensor_bytes(), 8);
        let first_span = match stored.tensor(first) {
            Some(value) => *value.span(),
            None => panic!("first tensor is missing"),
        };
        let second_span = match stored.tensor(second) {
            Some(value) => *value.span(),
            None => panic!("second tensor is missing"),
        };
        assert_eq!(first_span.allocation_index(), index);
        assert_eq!(second_span.allocation_index(), index);
        assert_eq!(first_span.offset(), 0);
        assert_eq!(first_span.length(), 3);
        assert_eq!(second_span.offset(), 3);
        assert_eq!(second_span.length(), 5);
    }
}

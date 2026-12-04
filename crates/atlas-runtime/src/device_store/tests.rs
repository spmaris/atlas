use std::collections::BTreeSet;

use atlas_backend::{DeviceAllocation, DeviceId};
use atlas_core::{StoredDType, TensorId, TensorRole, WeightGroupId};

use crate::{
    DeviceAllocationSpan, DeviceStore, DeviceStoreCapacity, DeviceStoreError, DeviceTensorBuffer,
    StagedDeviceWeightGroup,
};

use atlas_testkit::ok as require_ok;

fn device() -> DeviceId {
    DeviceId::new(atlas_backend_cpu::CPU_BACKEND, 0)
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
        DummyAllocation::on_device(DeviceId::new(atlas_backend_rocm::ROCM_BACKEND, 3), 8),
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

fn owned(byte_len: u64) -> super::OwnedDeviceAllocation<DummyAllocation> {
    super::OwnedDeviceAllocation {
        allocation: DummyAllocation::new(byte_len),
        byte_len,
    }
}

#[test]
fn held_spares_count_against_capacity_and_are_bounded_in_bytes() {
    let mut store = DeviceStore::<DummyAllocation>::new(DeviceStoreCapacity::new(100), device());

    assert!(
        store
            .keep_spares(vec![owned(4), owned(4), owned(32)])
            .is_empty()
    );
    assert_eq!(store.spare_bytes(), 40);
    assert_eq!(store.available_bytes(), 60);

    // The bound is twice the bytes of the group just handed over (2 x 12):
    // the oldest spares go first until the rest fit.
    let excess = store.keep_spares(vec![owned(4), owned(4), owned(4)]);
    assert_eq!(
        excess.iter().map(|a| a.byte_len()).collect::<Vec<_>>(),
        [4, 4, 32]
    );
    assert_eq!(store.spare_bytes(), 12);
    assert_eq!(store.available_bytes(), 88);

    assert_eq!(store.take_all_spares().len(), 3);
    assert_eq!(store.spare_bytes(), 0);
    assert_eq!(store.available_bytes(), 100);
}

#[test]
fn a_reservation_is_admitted_beside_spares_it_may_reuse() {
    let group = WeightGroupId::new(1);
    let mut store = DeviceStore::<DummyAllocation>::new(DeviceStoreCapacity::new(12), device());
    assert!(
        store
            .keep_spares(vec![owned(4), owned(4), owned(4)])
            .is_empty()
    );
    assert_eq!(store.available_bytes(), 0);

    // Spares count once: the load reuses them or releases them all first.
    require_ok(store.reserve_group(group, 12));
    assert_eq!(store.reserved_bytes() + store.spare_bytes(), 12);
    assert!(store.take_spare(WeightGroupId::new(2), 4).is_none());
    assert!(store.take_spare(group, 8).is_none());
    assert!(store.take_spare(group, 4).is_some());
    assert_eq!(store.reserved_bytes(), 4);
    assert_eq!(store.spare_bytes(), 8);
    assert_eq!(store.available_bytes(), 0);

    assert_eq!(store.take_all_spares().len(), 2);
    assert_eq!(store.reserved_bytes(), 12);
    assert_eq!(store.available_bytes(), 0);
    require_ok(store.cancel_reservation(group));
    assert_eq!(store.available_bytes(), 12);
}

#[test]
fn a_reservation_cannot_take_more_spares_than_it_reserved() {
    let group = WeightGroupId::new(1);
    let mut store = DeviceStore::<DummyAllocation>::new(DeviceStoreCapacity::new(12), device());
    assert!(
        store
            .keep_spares(vec![owned(4), owned(4), owned(4)])
            .is_empty()
    );
    require_ok(store.reserve_group(group, 4));
    assert!(store.take_spare(group, 4).is_some());
    assert!(store.take_spare(group, 4).is_none());
    assert_eq!(store.reserved_bytes() + store.spare_bytes(), 12);
    assert_eq!(store.keep_spares(vec![owned(4)]).len(), 1);
    assert_eq!(store.spare_bytes(), 8);
}

use atlas_backend::{DeviceAllocation, DeviceId};
use atlas_core::StoredDType;

use super::{
    ActivationReservation, ActivationStoreCapacity, DeviceActivationSpan, DeviceActivationStore,
    StagedDeviceActivation,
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
    let device = DeviceId::new(atlas_backend_cpu::CPU_BACKEND, 0);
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
    DeviceId::new(atlas_backend_cpu::CPU_BACKEND, 1)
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
    let device = DeviceId::new(atlas_backend_cpu::CPU_BACKEND, 0);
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
    let device = DeviceId::new(atlas_backend_cpu::CPU_BACKEND, 0);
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

#[test]
fn an_activation_written_in_place_is_no_input_and_comes_back() {
    let (device, mut store, input) = fixture();
    let output = committed_at(&mut store, device, 8);
    let bytes = store.resident_bytes();
    let written = store.write_in_place(output, |store, allocation, span| {
        assert!(store.rows_view(input).is_ok());
        assert!(matches!(
            store.rows_view(output),
            Err(ActivationRowsViewError::UnknownActivation { id }) if id == output
        ));
        assert_eq!(store.resident_bytes(), bytes);
        assert_eq!(
            (allocation.bytes, span.offset(), span.length()),
            (24, 8, 16)
        );
        Err::<(), &str>("the launch failed")
    });
    assert!(matches!(written, Ok(Err("the launch failed"))));
    assert_eq!(store.resident_bytes(), bytes);
    assert!(store.rows_view(output).is_ok());
    assert!(store.remove(output).is_ok());

    let gone = store.write_in_place(output, |_, _, _| ());
    assert!(matches!(gone, Err(ActivationStoreError::UnknownActivation { id }) if id == output));
}

#[test]
fn an_activation_without_its_allocation_is_refused_and_kept() {
    let (_, mut store, id) = fixture();
    tamper(&mut store, id).allocations.clear();
    let written = store.write_in_place(id, |_, _, _| panic!("written without an allocation"));
    assert!(matches!(
        written,
        Err(ActivationStoreError::MissingAllocation { index: 0 })
    ));
    assert!(store.activation(id).is_some());
}

use atlas_backends::{BackendKind, DeviceAllocation, DeviceId};
use atlas_core::{ActivationId, StoredDType};
use atlas_runtime::{
    ActivationStoreCapacity, ActivationStoreError, DeviceActivationSpan, DeviceActivationStore,
    StagedDeviceActivation,
};

struct TestAllocation {
    device: DeviceId,
    bytes: u64,
    released: bool,
}

impl DeviceAllocation for TestAllocation {
    fn device_id(&self) -> DeviceId {
        self.device
    }

    fn byte_len(&self) -> u64 {
        self.bytes
    }

    fn is_released(&self) -> bool {
        self.released
    }
}

fn allocation(device: DeviceId, bytes: u64) -> TestAllocation {
    TestAllocation {
        device,
        bytes,
        released: false,
    }
}

fn require_ok<T, E: std::fmt::Debug>(result: Result<T, E>) -> T {
    match result {
        Ok(value) => value,
        Err(error) => panic!("unexpected error: {error:?}"),
    }
}

#[test]
fn activation_commit_atomically_publishes_metadata_and_vec_owned_allocations() {
    let device = DeviceId::new(BackendKind::Cpu, 0);
    let mut store = DeviceActivationStore::new(ActivationStoreCapacity::new(24), device);
    let activation = require_ok(store.reserve(24));
    assert_eq!(activation, ActivationId::new(1));
    assert_eq!(store.reserved_bytes(), 24);
    assert!(store.activation(activation).is_none());

    let mut staged = StagedDeviceActivation::new(
        activation,
        StoredDType::F32,
        vec![1, 2],
        8,
        device,
        DeviceActivationSpan::new(1, 4, 8),
    );
    staged.push_allocation(allocation(device, 8), 8);
    staged.push_allocation(allocation(device, 16), 16);
    require_ok(store.commit(activation, staged));

    let published = match store.activation(activation) {
        Some(value) => value,
        None => panic!("complete activation was not published"),
    };
    assert_eq!(published.id(), activation);
    assert_eq!(published.logical_dtype(), StoredDType::F32);
    assert_eq!(published.shape(), &[1, 2]);
    assert_eq!(published.byte_len(), 8);
    assert_eq!(published.device_id(), device);
    assert_eq!(published.span(), DeviceActivationSpan::new(1, 4, 8));
    assert_eq!(published.allocations().len(), 2);
    assert_eq!(store.resident_bytes(), 24);
    assert_eq!(store.reserved_bytes(), 0);
}

#[test]
fn activation_capacity_refusal_and_failed_commit_publish_nothing() {
    let device = DeviceId::new(BackendKind::Cpu, 0);
    let mut store =
        DeviceActivationStore::<TestAllocation>::new(ActivationStoreCapacity::new(8), device);
    assert!(matches!(
        store.reserve(9),
        Err(ActivationStoreError::CapacityExceeded { .. })
    ));
    assert_eq!(store.reserved_bytes(), 0);

    let activation = require_ok(store.reserve(8));
    let mut staged = StagedDeviceActivation::new(
        activation,
        StoredDType::F32,
        vec![1, 2],
        8,
        device,
        DeviceActivationSpan::new(0, 4, 8),
    );
    staged.push_allocation(allocation(device, 8), 8);
    let failure = match store.commit(activation, staged) {
        Ok(()) => panic!("out-of-bounds activation was committed"),
        Err(value) => value,
    };
    assert!(matches!(
        failure.error(),
        ActivationStoreError::SpanOutOfBounds { .. }
    ));
    assert_eq!(failure.staged().allocations().len(), 1);
    assert!(store.activation(activation).is_none());
    assert_eq!(store.reserved_bytes(), 8);
    require_ok(store.cancel_reservation(activation));
    assert_eq!(store.available_bytes(), 8);
}

#[test]
fn activation_removal_returns_ownership_and_quarantine_permanently_withholds_capacity() {
    let device = DeviceId::new(BackendKind::Cpu, 0);
    let mut store = DeviceActivationStore::new(ActivationStoreCapacity::new(16), device);
    let activation = require_ok(store.reserve(8));
    let mut staged = StagedDeviceActivation::new(
        activation,
        StoredDType::F32,
        vec![1, 2],
        8,
        device,
        DeviceActivationSpan::new(0, 0, 8),
    );
    staged.push_allocation(allocation(device, 8), 8);
    require_ok(store.commit(activation, staged));

    let removed = require_ok(store.remove(activation));
    assert_eq!(removed.allocations().len(), 1);
    assert_eq!(store.resident_bytes(), 0);
    require_ok(store.quarantine_bytes(8));
    drop(removed);
    assert_eq!(store.quarantined_bytes(), 8);
    assert_eq!(store.available_bytes(), 8);
}

fn commit_f32(
    store: &mut DeviceActivationStore<TestAllocation>,
    device: DeviceId,
    shape: Vec<u64>,
    byte_len: u64,
    allocation_bytes: u64,
) -> Result<ActivationId, ActivationStoreError> {
    let activation = require_ok(store.reserve(allocation_bytes));
    let mut staged = StagedDeviceActivation::new(
        activation,
        StoredDType::F32,
        shape,
        byte_len,
        device,
        DeviceActivationSpan::new(0, 0, byte_len),
    );
    staged.push_allocation(allocation(device, allocation_bytes), allocation_bytes);
    match store.commit(activation, staged) {
        Ok(()) => Ok(activation),
        Err(failure) => {
            let error = failure.error().clone();
            require_ok(store.cancel_reservation(activation));
            Err(error)
        }
    }
}

#[test]
fn multi_row_activation_commits_in_one_allocation_and_exposes_a_rows_view() {
    let device = DeviceId::new(BackendKind::Cpu, 0);
    let mut store = DeviceActivationStore::new(ActivationStoreCapacity::new(48), device);
    let activation = require_ok(commit_f32(&mut store, device, vec![3, 2], 24, 24));

    let published = match store.activation(activation) {
        Some(value) => value,
        None => panic!("multi-row activation was not published"),
    };
    assert_eq!(published.shape(), &[3, 2]);
    assert_eq!(published.byte_len(), 24);
    assert_eq!(published.allocations().len(), 1);
    assert_eq!(store.resident_bytes(), 24);
    assert_eq!(store.available_bytes(), 24);

    let rows = require_ok(store.rows_view(activation));
    assert_eq!(rows.rows(), 3);
    assert_eq!(rows.width(), 2);
    assert_eq!(rows.view().offset(), 0);
    assert_eq!(rows.view().length(), 24);

    let removed = require_ok(store.remove(activation));
    assert_eq!(removed.allocations().len(), 1);
    assert_eq!(store.resident_bytes(), 0);
    assert_eq!(store.available_bytes(), 48);
    assert!(matches!(
        store.rows_view(activation),
        Err(atlas_runtime::ActivationRowsViewError::UnknownActivation { .. })
    ));
}

#[test]
fn multi_row_accounting_is_by_bytes_for_reserve_quarantine_and_capacity() {
    let device = DeviceId::new(BackendKind::Cpu, 0);
    let mut store =
        DeviceActivationStore::<TestAllocation>::new(ActivationStoreCapacity::new(32), device);
    let activation = require_ok(store.reserve(24));
    assert_eq!(store.reserved_bytes(), 24);
    assert_eq!(store.available_bytes(), 8);
    assert!(matches!(
        store.reserve(8),
        Err(ActivationStoreError::ReservationInProgress { .. })
    ));
    require_ok(store.cancel_reservation(activation));
    assert!(matches!(
        store.reserve(36),
        Err(ActivationStoreError::CapacityExceeded { requested: 36, .. })
    ));
    require_ok(store.quarantine_bytes(24));
    assert_eq!(store.available_bytes(), 8);
    assert!(matches!(
        store.reserve(24),
        Err(ActivationStoreError::CapacityExceeded {
            requested: 24,
            quarantined: 24,
            ..
        })
    ));
}

#[test]
fn multi_row_commit_rejects_zero_rows_wrong_bytes_and_checked_overflow() {
    let device = DeviceId::new(BackendKind::Cpu, 0);
    let mut store = DeviceActivationStore::new(ActivationStoreCapacity::new(64), device);
    assert!(matches!(
        commit_f32(&mut store, device, vec![0, 2], 8, 8),
        Err(ActivationStoreError::ShapeMismatch { .. })
    ));
    assert!(matches!(
        commit_f32(&mut store, device, vec![3, 2], 8, 8),
        Err(ActivationStoreError::LogicalByteMismatch {
            expected: 24,
            actual: 8
        })
    ));
    assert!(matches!(
        commit_f32(&mut store, device, vec![1 << 62, 2], 8, 8),
        Err(ActivationStoreError::ShapeByteOverflow)
    ));
    assert!(matches!(
        commit_f32(&mut store, device, vec![1 << 61, 2], 8, 8),
        Err(ActivationStoreError::ShapeByteOverflow)
    ));
    assert!(matches!(
        commit_f32(&mut store, device, vec![2, 2, 2], 32, 32),
        Err(ActivationStoreError::ShapeMismatch { .. })
    ));
    assert_eq!(store.resident_bytes(), 0);
    assert_eq!(store.reserved_bytes(), 0);
}

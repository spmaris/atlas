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

use std::error::Error;

use atlas_backend::BackendError;
use atlas_core::ActivationId;

use super::{ActivationStoreError, RuntimeError, SchedulerError};

#[test]
fn activation_cleanup_exposes_primary_source_chain_and_cleanup_summary() {
    let activation = ActivationId::new(9);
    let error = RuntimeError::ActivationCleanup {
        activation,
        primary: Box::new(RuntimeError::Scheduler(SchedulerError::UnknownOperation {
            operation_index: 17,
        })),
        release: Some(Box::new(BackendError::ZeroByteDeviceAllocation)),
        additional_release_failures: 2,
        store: Some(Box::new(ActivationStoreError::MissingReservation {
            id: activation,
        })),
        additional_store_failures: 3,
    };

    let primary = match error.source() {
        Some(value) => value,
        None => panic!("activation cleanup did not expose its primary error"),
    };
    let primary_runtime = match primary.downcast_ref::<Box<RuntimeError>>() {
        Some(value) => value.as_ref(),
        None => panic!("cleanup source is not RuntimeError: {primary:?}"),
    };
    assert!(matches!(
        primary_runtime,
        RuntimeError::Scheduler(SchedulerError::UnknownOperation {
            operation_index: 17,
        })
    ));
    assert!(matches!(
        primary
            .source()
            .and_then(|value| value.downcast_ref::<SchedulerError>()),
        Some(SchedulerError::UnknownOperation {
            operation_index: 17,
        })
    ));

    let display = error.to_string();
    assert!(display.contains("schedule action construction failed"));
    assert!(display.contains("release=Some"));
    assert!(display.contains("additional_release_failures=2"));
    assert!(display.contains("store=Some"));
    assert!(display.contains("additional_store_failures=3"));
}

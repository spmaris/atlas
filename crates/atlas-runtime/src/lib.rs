#![allow(
    clippy::question_mark,
    reason = "Atlas requires explicit match-based Result propagation at subsystem boundaries"
)]

mod activation_store;
mod device_store;
mod error;
mod host_store;
mod residency;
mod runtime;
mod scheduler;

pub use activation_store::{
    ActivationStoreCapacity, ActivationStoreCommitFailure, DeviceActivation, DeviceActivationSpan,
    DeviceActivationStore, OwnedActivationAllocation, StagedDeviceActivation,
};
pub use device_store::{
    DeviceAllocationSpan, DeviceStore, DeviceStoreCapacity, DeviceStoreCommitFailure,
    DeviceTensorBuffer, DeviceWeightGroup, OwnedDeviceAllocation, StagedDeviceWeightGroup,
};
pub use error::{
    ActivationStoreError, DeviceCleanupFailure, DeviceStoreError, HostStoreError, LinearContract,
    ResidencyError, RuntimeDeviceCapacityError, RuntimeError, SchedulerError,
};
pub use host_store::{HostStore, HostStoreCapacity, HostTensorBuffer, HostWeightGroup};
pub use residency::{
    BackingState, FailureKind, ResidencyManager, ResidencyState, ResidencyTier,
    ResidencyTransition, TierFailure, TierState,
};
pub use runtime::{
    ActivationEvictionOutcome, DeviceEvictionOutcome, HostEvictionOutcome, Runtime,
    RuntimeDeviceCapacity, SchedulerActionOutcome,
};
pub use scheduler::{OperationInput, RoutingDecision, Scheduler, SchedulerAction};

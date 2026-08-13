#![allow(
    clippy::question_mark,
    reason = "Atlas requires explicit match-based Result propagation at subsystem boundaries"
)]

mod device_store;
mod error;
mod host_store;
mod residency;
mod runtime;
mod scheduler;

pub use device_store::{
    DeviceAllocationSpan, DeviceStore, DeviceStoreCapacity, DeviceStoreCommitFailure,
    DeviceTensorBuffer, DeviceWeightGroup, OwnedDeviceAllocation, StagedDeviceWeightGroup,
};
pub use error::{
    DeviceCleanupFailure, DeviceStoreError, HostStoreError, ResidencyError, RuntimeError,
    SchedulerError,
};
pub use host_store::{HostStore, HostStoreCapacity, HostTensorBuffer, HostWeightGroup};
pub use residency::{
    BackingState, FailureKind, ResidencyManager, ResidencyState, ResidencyTier,
    ResidencyTransition, TierFailure, TierState,
};
pub use runtime::{DeviceEvictionOutcome, HostEvictionOutcome, Runtime, SchedulerActionOutcome};
pub use scheduler::{RoutingDecision, Scheduler, SchedulerAction};

#![allow(
    clippy::question_mark,
    reason = "Atlas requires explicit match-based Result propagation at subsystem boundaries"
)]

mod activation_store;
#[cfg(test)]
#[allow(
    dead_code,
    reason = "the shared adapter fixture is included whole; unit tests use a subset"
)]
#[path = "../tests/support/deepseek_adapter_fixture.rs"]
mod adapter_fixture;
mod device_store;
mod error;
#[cfg(test)]
#[allow(
    dead_code,
    reason = "the shared fixture is included whole; unit tests use a subset"
)]
#[path = "../tests/support/latent_fixture.rs"]
mod fixture;
mod host_store;
mod observability;
#[cfg(test)]
#[allow(
    dead_code,
    reason = "the shared oracle is included whole; unit tests use a subset"
)]
#[path = "../tests/support/deepseek_v4_oracle/mod.rs"]
mod oracle;
pub use observability::ExpertMeasurements;
mod residency;
mod runtime;
mod scheduler;
pub use atlas_core::RoutingDecision;
pub use observability::RoutingMeasurements;
pub use observability::{
    CleanupStatus, PreparationMeasurements, ResolutionResult, WeightMovement, WeightResolution,
    WeightResolutionOutcome, WeightSource,
};
pub use observability::{TokenExecution, TokenSummary};

pub use activation_store::{
    ActivationRowsView, ActivationStoreCapacity, ActivationStoreCommitFailure, DeviceActivation,
    DeviceActivationSpan, DeviceActivationStore, OwnedActivationAllocation, StagedDeviceActivation,
};
pub use device_store::{
    DeviceAllocationSpan, DeviceStore, DeviceStoreCapacity, DeviceStoreCommitFailure,
    DeviceTensorBuffer, DeviceWeightGroup, OwnedDeviceAllocation, StagedDeviceWeightGroup,
};
pub use error::{
    ActivationRowsViewError, ActivationStoreError, DeviceCleanupFailure, DeviceStoreError,
    HostStoreError, LinearContract, ResidencyError, RuntimeDeviceCapacityError, RuntimeError,
    SchedulerError,
};
pub use host_store::{HostStore, HostStoreCapacity, HostTensorBuffer, HostWeightGroup};
pub use residency::{
    BackingState, FailureKind, ResidencyManager, ResidencyState, ResidencyTier,
    ResidencyTransition, TierFailure, TierState,
};
pub use runtime::RouterActionOutcome;
pub use runtime::forward::{ForwardOutcome, select_next_token};
pub use runtime::{
    ActivationEvictionOutcome, DeviceEvictionOutcome, HostEvictionOutcome, Runtime,
    RuntimeDeviceCapacity, SchedulerActionOutcome,
};
pub use scheduler::SelectedWeightWork;
pub use scheduler::{OperationInput, Scheduler, SchedulerAction};

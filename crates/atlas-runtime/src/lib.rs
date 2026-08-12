#![allow(
    clippy::question_mark,
    reason = "Atlas requires explicit match-based Result propagation at subsystem boundaries"
)]

mod error;
mod residency;
mod runtime;
mod scheduler;

pub use error::{ResidencyError, RuntimeError, SchedulerError};
pub use residency::{
    BackingState, FailureKind, ResidencyManager, ResidencyState, ResidencyTier,
    ResidencyTransition, TierFailure, TierState,
};
pub use runtime::Runtime;
pub use scheduler::{RoutingDecision, Scheduler, SchedulerAction};

use atlas_core::{ActivationId, HyperConnectionSite};
use atlas_runtime::SchedulerActionOutcome;

use super::*;

pub(super) fn forward_error(error: RuntimeError) -> HarnessError {
    HarnessError::Forward {
        reason: runtime_failure_reason(&error),
    }
}

pub(super) fn slot(
    slots: &[Option<ActivationId>; 4],
    index: usize,
) -> Result<ActivationId, HarnessError> {
    match slots[index] {
        Some(value) => Ok(value),
        None => Err(HarnessError::Forward {
            reason: "a forward slot the plan order requires is empty",
        }),
    }
}

pub(super) fn executed(outcome: SchedulerActionOutcome) -> Result<ActivationId, HarnessError> {
    match outcome {
        SchedulerActionOutcome::Executed { activation, .. } => Ok(activation),
        _ => Err(HarnessError::Forward {
            reason: "an operation did not publish one activation",
        }),
    }
}

pub(super) fn site_label(site: HyperConnectionSite) -> &'static str {
    match site {
        HyperConnectionSite::Attention => "attn",
        HyperConnectionSite::FeedForward => "ffn",
    }
}

/// Publishes `id` into an empty slot; the private driver rejects an occupied one (`forward_plan.rs:93`).
pub(super) fn put(
    slots: &mut [Option<ActivationId>; 4],
    index: usize,
    id: ActivationId,
) -> Result<(), HarnessError> {
    match slots[index] {
        None => {
            slots[index] = Some(id);
            Ok(())
        }
        Some(_) => Err(HarnessError::Forward {
            reason: "a forward slot about to be written is still occupied",
        }),
    }
}

/// Operation `index + 1` must be the `SparseExperts` of `layer` (`forward_plan.rs:251-258`).
pub(super) fn check_routed_operation(
    plan: &ModelPlan,
    index: usize,
    layer: u32,
) -> Result<(), HarnessError> {
    match plan.operations().get(index + 1) {
        Some(operation) if operation.kind() == &OperationKind::SparseExperts { layer } => Ok(()),
        _ => Err(HarnessError::Forward {
            reason: "a routing operation is not followed by its layer's sparse experts",
        }),
    }
}

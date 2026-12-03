use super::*;
use crate::{DeviceActivation, ExpertMeasurements};

#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum StageSynchronization {
    #[default]
    PerStage,
    /// Skip the per-launch waits of the selected stages and wait once at the
    /// end of the stage instead.
    Deferred { experts: bool },
}

struct RetiringActivation<A> {
    activation: ActivationId,
    bytes: u64,
    allocations: Vec<OwnedActivationAllocation<A>>,
}

pub(super) struct StageSynchronizationState<A> {
    policy: StageSynchronization,
    window_open: bool,
    /// The barrier of this window failed: nothing may be released any more.
    barrier_failed: bool,
    range: Option<(usize, usize)>,
    retiring: Vec<RetiringActivation<A>>,
}

impl<A> StageSynchronizationState<A> {
    pub(super) const fn new() -> Self {
        Self {
            policy: StageSynchronization::PerStage,
            window_open: false,
            barrier_failed: false,
            range: None,
            retiring: Vec::new(),
        }
    }
}

impl<B: DeviceMemoryBackend> Runtime<B> {
    #[must_use]
    pub fn with_stage_synchronization(mut self, policy: StageSynchronization) -> Self {
        self.stage_sync.policy = policy;
        self
    }

    #[must_use]
    pub const fn stage_synchronization(&self) -> StageSynchronization {
        self.stage_sync.policy
    }

    pub(super) fn open_expert_deferral(&mut self) {
        self.stage_sync.window_open = matches!(
            self.stage_sync.policy,
            StageSynchronization::Deferred { experts: true }
        );
        self.stage_sync.barrier_failed = false;
    }

    pub(super) fn close_expert_deferral(&mut self) {
        self.stage_sync.window_open = false;
    }

    /// Whether the wait after the launch of operation `op` is skipped. A
    /// skipped wait is recorded so the barrier can name what it covers.
    pub(super) fn defers_expert_wait(&mut self, op: usize) -> bool {
        if !self.stage_sync.window_open {
            return false;
        }
        self.stage_sync.range = match self.stage_sync.range {
            Some((first, last)) => Some((first.min(op), last.max(op))),
            None => Some((op, op)),
        };
        true
    }

    /// Holds a removed activation back until the barrier when deferral is
    /// active. Returns it unchanged when it must be released now.
    pub(super) fn retire_if_deferred(
        &mut self,
        activation: ActivationId,
        removed: DeviceActivation<B::Allocation>,
        bytes: u64,
    ) -> Option<DeviceActivation<B::Allocation>> {
        if !self.stage_sync.window_open {
            return Some(removed);
        }
        match self.activation_store.retire_bytes(bytes) {
            Ok(()) => {
                self.stage_sync.retiring.push(RetiringActivation {
                    activation,
                    bytes,
                    allocations: removed.into_allocations(),
                });
                None
            }
            Err(_) => Some(removed),
        }
    }

    pub(super) fn flush_deferred(
        &mut self,
        op: usize,
        m: &mut ExpertMeasurements,
    ) -> Result<(), RuntimeError> {
        if self.stage_sync.barrier_failed
            || (self.stage_sync.range.is_none() && self.stage_sync.retiring.is_empty())
        {
            return Ok(());
        }
        let start = Instant::now();
        let outcome = self.flush_barrier_and_release(op);
        crate::observability::add_time(
            &mut m.barrier_nanoseconds,
            start.elapsed().as_nanos(),
            &mut m.measurement_saturated,
        );
        outcome
    }

    /// The barrier of an operation that already failed: the original error
    /// wins, so a failure here is only reported.
    pub(super) fn flush_after_failure(&mut self, op: usize, m: &mut ExpertMeasurements) {
        match self.flush_deferred(op, m) {
            Ok(()) => {}
            Err(error) => tracing::error!(
                operation_index = op,
                error = %error,
                "deferred barrier failed after an expert stage failure"
            ),
        }
    }

    fn flush_barrier_and_release(&mut self, op: usize) -> Result<(), RuntimeError> {
        match self.device_memory.synchronize_device_transfers() {
            Ok(()) => {}
            Err(source) => {
                self.stage_sync.barrier_failed = true;
                let (first_operation, last_operation) = self.stage_sync.range.unwrap_or((op, op));
                return Err(RuntimeError::DeferredSynchronize(
                    crate::DeferredSynchronizeFailure {
                        first_operation,
                        last_operation,
                        retiring_bytes: self.activation_store.retiring_bytes(),
                        source,
                    },
                ));
            }
        }
        self.stage_sync.range = None;
        let mut first: Option<RuntimeError> = None;
        for item in std::mem::take(&mut self.stage_sync.retiring) {
            let RetiringActivation {
                activation,
                bytes,
                mut allocations,
            } = item;
            let mut failures = ReleaseFailures::none();
            release_activation_allocations(
                &mut self.device_memory,
                &mut allocations,
                &mut failures,
            );
            let uncertain_bytes = failures.uncertain_bytes();
            drop(allocations);
            let mut errors = Vec::new();
            if let Some((source, additional_failures)) = failures.into_primary() {
                errors.push(RuntimeError::ActivationRelease {
                    activation,
                    additional_failures,
                    source,
                });
            }
            if uncertain_bytes != 0 {
                match self.activation_store.quarantine_bytes(uncertain_bytes) {
                    Ok(()) => tracing::warn!(
                        activation_id = activation.value(),
                        quarantined_bytes = uncertain_bytes,
                        total_quarantined_bytes = self.activation_store.quarantined_bytes(),
                        backend_kind = self.device_memory.device().backend().name(),
                        device_ordinal = self.device_memory.device().ordinal(),
                        release = "uncertain",
                        phase = "deferred_release",
                        result = "failed",
                        "withheld activation capacity after deferred release failure"
                    ),
                    Err(source) => {
                        errors.push(RuntimeError::ActivationStore { activation, source })
                    }
                }
            }
            match self.activation_store.release_retiring_bytes(bytes) {
                Ok(()) => {}
                Err(source) => errors.push(RuntimeError::ActivationStore { activation, source }),
            }
            for error in errors {
                match first {
                    None => first = Some(error),
                    Some(_) => tracing::error!(
                        activation_id = activation.value(),
                        error = %error,
                        "further failure while releasing retired activations"
                    ),
                }
            }
        }
        match first {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }
}

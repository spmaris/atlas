//! Opt-in deferral of the per-launch waits of the expert stage and, with
//! `rest`, of the rest of a token's forward pass.
//!
//! Every launch of a stream is ordered after the previous one, so waiting after
//! each launch is not needed for correctness. With
//! `StageSynchronization::Deferred { experts: true, .. }` the expert stage skips
//! those waits and the activations it retires are held back (their bytes still
//! counted against capacity) until one barrier has confirmed every launch
//! finished. With `rest: true` a token-wide window does the same for every
//! other launch of the token; a host readback is a real wait that also ends the
//! deferral. A device free may itself wait for the device, so releases must
//! not run earlier than a barrier.

use super::launched_weights::LaunchedWeights;
use super::*;
use crate::{DeviceActivation, ExpertMeasurements};

#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum StageSynchronization {
    #[default]
    PerStage,
    /// Skip the per-launch waits of the selected stages and wait once at the
    /// end of the stage instead.
    Deferred { experts: bool, rest: bool },
}

struct RetiringActivation<A> {
    activation: ActivationId,
    bytes: u64,
    allocations: Vec<OwnedActivationAllocation<A>>,
}

pub(super) struct StageSynchronizationState<A> {
    policy: StageSynchronization,
    expert_window: bool,
    token_window: bool,
    token_barrier_nanoseconds: u128,
    /// The barrier of this window failed: nothing may be released any more.
    barrier_failed: bool,
    range: Option<(usize, usize)>,
    retiring: Vec<RetiringActivation<A>>,
    pub(super) launched: LaunchedWeights,
    /// Groups staged by idle copies, for tests.
    #[cfg(test)]
    pub(super) idle_groups: u64,
    /// For every stage that launched early: the places of its contributions in
    /// the order they were added, for tests.
    #[cfg(test)]
    pub(super) early_stages: Vec<Vec<usize>>,
    /// Rows of every slice of grouped experts, for tests.
    #[cfg(test)]
    pub(super) grouped_slices: Vec<usize>,
    /// Whether paused rows with their grouped outputs ever held more than half
    /// the free activation capacity, for tests.
    #[cfg(test)]
    pub(super) grouped_over_half: bool,
    /// How often waiting reads were put into the order of the experts, for tests.
    #[cfg(test)]
    pub(super) ordered_reads: usize,
    /// Leaves launched groups unrecorded, for the control of the card tests.
    #[cfg(test)]
    pub(super) never_marked: bool,
}

impl<A> StageSynchronizationState<A> {
    pub(super) const fn new() -> Self {
        Self {
            policy: StageSynchronization::PerStage,
            expert_window: false,
            token_window: false,
            token_barrier_nanoseconds: 0,
            barrier_failed: false,
            range: None,
            retiring: Vec::new(),
            launched: LaunchedWeights::new(),
            #[cfg(test)]
            idle_groups: 0,
            #[cfg(test)]
            early_stages: Vec::new(),
            #[cfg(test)]
            grouped_slices: Vec::new(),
            #[cfg(test)]
            grouped_over_half: false,
            #[cfg(test)]
            ordered_reads: 0,
            #[cfg(test)]
            never_marked: false,
        }
    }
}

pub(crate) fn wait_unless_deferred(
    defer: bool,
    wait: impl FnOnce() -> Result<(), BackendError>,
) -> Result<(), BackendError> {
    if defer { Ok(()) } else { wait() }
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
        self.stage_sync.expert_window = matches!(
            self.stage_sync.policy,
            StageSynchronization::Deferred { experts: true, .. }
        );
        if !self.stage_sync.token_window {
            self.stage_sync.barrier_failed = false;
        }
    }

    pub(super) fn close_expert_deferral(&mut self) {
        self.stage_sync.expert_window = false;
    }

    /// Whether the wait after the launch of operation `op` is skipped. A
    /// skipped wait is recorded so the barrier can name what it covers.
    pub(super) fn defers_expert_wait(&mut self, op: usize) -> bool {
        if !self.stage_sync.expert_window {
            return false;
        }
        self.record_skipped_wait(op);
        true
    }

    fn record_skipped_wait(&mut self, op: usize) {
        self.stage_sync.range = match self.stage_sync.range {
            Some((first, last)) => Some((first.min(op), last.max(op))),
            None => Some((op, op)),
        };
    }

    pub(super) fn open_token_deferral(&mut self) {
        self.stage_sync.token_window = matches!(
            self.stage_sync.policy,
            StageSynchronization::Deferred { rest: true, .. }
        );
        self.stage_sync.barrier_failed = false;
        self.stage_sync.token_barrier_nanoseconds = 0;
    }

    pub(super) const fn token_deferral_open(&self) -> bool {
        self.stage_sync.token_window
    }

    pub(super) fn close_token_deferral(&mut self) -> u128 {
        self.stage_sync.token_window = false;
        std::mem::take(&mut self.stage_sync.token_barrier_nanoseconds)
    }

    pub(super) fn numerical_measurements(
        &mut self,
        op: usize,
    ) -> crate::observability::ExecutionMeasurements {
        crate::observability::ExecutionMeasurements {
            defer: self.defers_wait(op),
            ..Default::default()
        }
    }

    pub(super) fn defers_wait(&mut self, op: usize) -> bool {
        if !self.stage_sync.token_window {
            return false;
        }
        self.record_skipped_wait(op);
        true
    }

    pub(super) fn flush_into_token(&mut self, op: usize) -> Result<(), RuntimeError> {
        let start = Instant::now();
        let outcome = self.flush_outstanding(op);
        self.stage_sync.token_barrier_nanoseconds = self
            .stage_sync
            .token_barrier_nanoseconds
            .saturating_add(start.elapsed().as_nanos());
        outcome
    }

    /// Records that launches read `group`'s weights. Without a window every
    /// launch is waited for, so nothing is recorded.
    pub(super) fn mark_weight_group_launched(&mut self, group: WeightGroupId) {
        #[cfg(test)]
        if self.stage_sync.never_marked {
            return;
        }
        if self.stage_sync.expert_window || self.stage_sync.token_window {
            self.stage_sync.launched.insert(group);
        }
    }

    /// A real wait before the allocations of `victims` are overwritten, when a
    /// launch has read one of them since the last wait that succeeded. Not
    /// `flush_outstanding`, which skips the wait after a failed barrier and
    /// when nothing is recorded as deferred.
    pub(super) fn wait_before_reuse(
        &mut self,
        victims: &[WeightGroupId],
        op: usize,
    ) -> Result<(), RuntimeError> {
        if !self.stage_sync.launched.contains_any(victims) {
            return Ok(());
        }
        let start = Instant::now();
        let outcome = self.flush_barrier_and_release(op);
        self.stage_sync.token_barrier_nanoseconds = self
            .stage_sync
            .token_barrier_nanoseconds
            .saturating_add(start.elapsed().as_nanos());
        outcome
    }

    /// One barrier before a token window's walk starts or before the embedding
    /// row is overwritten, when the window has something deferred. Does nothing
    /// otherwise. Staging weight groups needs none: see `wait_before_reuse`.
    pub(super) fn flush_before_staging(&mut self, op: usize) -> Result<(), RuntimeError> {
        if !self.stage_sync.token_window {
            return Ok(());
        }
        self.flush_into_token(op)
    }

    /// A real wait (a host readback) just succeeded: the device is idle, so
    /// what is retiring can be released without another barrier.
    pub(super) fn release_after_wait(&mut self) -> Result<(), RuntimeError> {
        if self.stage_sync.barrier_failed {
            return Ok(());
        }
        if self.stage_sync.range.is_none() && self.stage_sync.retiring.is_empty() {
            self.stage_sync.launched.clear();
            return Ok(());
        }
        let start = Instant::now();
        let outcome = self.release_retiring();
        self.stage_sync.token_barrier_nanoseconds = self
            .stage_sync
            .token_barrier_nanoseconds
            .saturating_add(start.elapsed().as_nanos());
        outcome
    }

    /// Reserves an activation; when capacity is short only because retired
    /// activations still count, one barrier releases them and the reservation
    /// is retried.
    pub(super) fn reserve_activation(
        &mut self,
        op: usize,
        bytes: u64,
    ) -> Result<ActivationId, RuntimeError> {
        let mut reserved = self.activation_store.reserve(bytes);
        if matches!(reserved, Err(ActivationStoreError::CapacityExceeded { .. }))
            && self.activation_store.retiring_bytes() > 0
        {
            match self.flush_into_token(op) {
                Ok(()) => reserved = self.activation_store.reserve(bytes),
                Err(error) => return Err(error),
            }
        }
        match reserved {
            Ok(value) => Ok(value),
            Err(ActivationStoreError::CapacityExceeded { .. }) => {
                Err(RuntimeError::InsufficientActivationCapacity {
                    required: bytes,
                    available: self.activation_store.available_bytes(),
                })
            }
            Err(source) => Err(RuntimeError::ActivationStore {
                activation: ActivationId::new(0),
                source,
            }),
        }
    }

    /// Holds a removed activation back until the barrier when deferral is
    /// active. Returns it unchanged when it must be released now.
    pub(super) fn retire_if_deferred(
        &mut self,
        activation: ActivationId,
        removed: DeviceActivation<B::Allocation>,
        bytes: u64,
    ) -> Option<DeviceActivation<B::Allocation>> {
        if !self.stage_sync.expert_window && !self.stage_sync.token_window {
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

    /// One barrier over everything deferred, then the release of every
    /// retiring allocation. On success the releases follow the barrier. A
    /// failed barrier keeps them withheld, still counted, until a later barrier
    /// or the drop of their allocations; those releases then rely on the
    /// backend release waiting for outstanding device work, as no barrier
    /// confirmed the device idle. A release failure after a successful barrier
    /// quarantines the bytes like the immediate path does.
    /// After a failed barrier the rest of the operation does not try again.
    pub(super) fn flush_deferred(
        &mut self,
        op: usize,
        m: &mut ExpertMeasurements,
    ) -> Result<(), RuntimeError> {
        let start = Instant::now();
        let outcome = self.flush_outstanding(op);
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

    pub(super) fn flush_outstanding(&mut self, op: usize) -> Result<(), RuntimeError> {
        if self.stage_sync.barrier_failed
            || (self.stage_sync.range.is_none() && self.stage_sync.retiring.is_empty())
        {
            return Ok(());
        }
        self.flush_barrier_and_release(op)
    }

    fn flush_barrier_and_release(&mut self, op: usize) -> Result<(), RuntimeError> {
        match self.device_memory.wait() {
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
        self.release_retiring()
    }

    /// Only after a wait that succeeded.
    pub(super) fn release_retiring(&mut self) -> Result<(), RuntimeError> {
        self.stage_sync.launched.clear();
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

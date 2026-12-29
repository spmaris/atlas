use super::*;

/// Accumulates release failures without abandoning the remaining allocations.
///
/// `uncertain_bytes` totals the allocations whose *explicit* release failed.
/// Their `Drop` fallback may still succeed, but the runtime cannot observe
/// that, so those bytes must be treated as still held by the device.
pub(super) struct ReleaseFailures {
    first: Option<BackendError>,
    additional: usize,
    uncertain_bytes: u64,
}

impl ReleaseFailures {
    pub(super) const fn none() -> Self {
        Self {
            first: None,
            additional: 0,
            uncertain_bytes: 0,
        }
    }

    fn record(&mut self, error: BackendError, byte_len: u64) {
        self.uncertain_bytes = self.uncertain_bytes.saturating_add(byte_len);
        match self.first {
            None => self.first = Some(error),
            Some(_) => self.additional = self.additional.saturating_add(1),
        }
    }

    pub(super) const fn uncertain_bytes(&self) -> u64 {
        self.uncertain_bytes
    }

    pub(super) fn into_primary(self) -> Option<(BackendError, usize)> {
        match self.first {
            Some(error) => Some((error, self.additional)),
            None => None,
        }
    }
}

/// Accumulates activation-store cleanup failures without replacing an earlier
/// cleanup error with a later reservation-cancellation error.
struct ActivationStoreFailures {
    first: Option<ActivationStoreError>,
    additional: usize,
}

impl ActivationStoreFailures {
    const fn none() -> Self {
        Self {
            first: None,
            additional: 0,
        }
    }

    fn record(&mut self, error: ActivationStoreError) {
        match self.first {
            None => self.first = Some(error),
            Some(_) => self.additional = self.additional.saturating_add(1),
        }
    }

    fn into_primary(self) -> Option<(ActivationStoreError, usize)> {
        match self.first {
            Some(error) => Some((error, self.additional)),
            None => None,
        }
    }
}

pub(super) fn release_all<B: DeviceMemoryBackend>(
    device_memory: &mut B,
    allocations: &mut [OwnedDeviceAllocation<B::Allocation>],
    failures: &mut ReleaseFailures,
) {
    for owned in allocations.iter_mut() {
        let byte_len = owned.byte_len();
        match device_memory.release_device_allocation(owned.allocation_mut()) {
            Ok(()) => {}
            Err(error) => failures.record(error, byte_len),
        }
    }
}

pub(super) fn release_activation_allocations<B: DeviceMemoryBackend>(
    device_memory: &mut B,
    allocations: &mut [OwnedActivationAllocation<B::Allocation>],
    failures: &mut ReleaseFailures,
) {
    for owned in allocations.iter_mut() {
        let byte_len = owned.byte_len();
        match device_memory.release_device_allocation(owned.allocation_mut()) {
            Ok(()) => {}
            Err(error) => failures.record(error, byte_len),
        }
    }
}

pub(super) fn release_kv_cache_allocations<B: DeviceMemoryBackend>(
    device_memory: &mut B,
    allocations: &mut [OwnedKvCacheAllocation<B::Allocation>],
    failures: &mut ReleaseFailures,
) {
    for owned in allocations.iter_mut() {
        let byte_len = owned.byte_len();
        match device_memory.release_device_allocation(owned.allocation_mut()) {
            Ok(()) => {}
            Err(error) => failures.record(error, byte_len),
        }
    }
}

pub(crate) fn cancel_activation_reservation<A: DeviceAllocation>(
    store: &mut DeviceActivationStore<A>,
    activation: ActivationId,
    primary: RuntimeError,
) -> RuntimeError {
    match store.cancel_reservation(activation) {
        Ok(()) => primary,
        Err(cleanup) => RuntimeError::ActivationCleanup {
            activation,
            primary: Box::new(primary),
            release: None,
            additional_release_failures: 0,
            store: Some(Box::new(cleanup)),
            additional_store_failures: 0,
        },
    }
}

pub(crate) fn cleanup_staged_activation<B: DeviceMemoryBackend>(
    store: &mut DeviceActivationStore<B::Allocation>,
    device_memory: &mut B,
    activation: ActivationId,
    staged: StagedDeviceActivation<B::Allocation>,
    primary: RuntimeError,
    execution: atlas_core::ExecutionContext,
    operation_index: usize,
) -> RuntimeError {
    let mut allocations = staged.into_allocations();
    let mut failures = ReleaseFailures::none();
    release_activation_allocations(device_memory, &mut allocations, &mut failures);
    let uncertain = failures.uncertain_bytes();
    let release = failures.into_primary();
    drop(allocations);
    let mut store_failures = ActivationStoreFailures::none();
    if uncertain != 0 {
        match store.quarantine_bytes(uncertain) {
            Ok(()) => {
                tracing::warn!(
                    activation_id = activation.value(),
                    quarantined_bytes = uncertain,
                    total_quarantined_bytes = store.quarantined_bytes(),
                    backend_kind = device_memory.device().backend().name(),
                    device_ordinal = device_memory.device().ordinal(),
                    release = "uncertain",
                    phase = "cleanup",
                    result = "quarantined",
                    operation_index,
                    execution_trace_id = execution.execution_trace_id().value(),
                    token_id = execution.token_id().value(),
                    token_position = execution.token_position().value(),
                    "withheld activation capacity after release failure"
                );
            }
            Err(error) => store_failures.record(error),
        }
    }
    match store.cancel_reservation(activation) {
        Ok(()) => {}
        Err(error) => store_failures.record(error),
    }
    let store_failure = store_failures.into_primary();
    match (release, store_failure) {
        (None, None) => primary,
        (release, store) => {
            let (release, additional_release_failures) = match release {
                Some((error, additional)) => (Some(Box::new(error)), additional),
                None => (None, 0),
            };
            let (store, additional_store_failures) = match store {
                Some((error, additional)) => (Some(Box::new(error)), additional),
                None => (None, 0),
            };
            RuntimeError::ActivationCleanup {
                activation,
                primary: Box::new(primary),
                release,
                additional_release_failures,
                store,
                additional_store_failures,
            }
        }
    }
}

/// Withholds bytes whose physical release could not be confirmed.
///
/// Called on every cleanup path so that a failed explicit release can never be
/// converted back into admissible logical capacity.
pub(super) fn quarantine_uncertain_bytes<A: DeviceAllocation>(
    device_store: &mut DeviceStore<A>,
    group: WeightGroupId,
    uncertain_bytes: u64,
) -> Option<DeviceStoreError> {
    if uncertain_bytes == 0 {
        return None;
    }
    match device_store.quarantine_bytes(uncertain_bytes) {
        Ok(()) => {
            // The release failure itself is returned to the caller and reported
            // once at the operational boundary. This records only the capacity
            // consequence, which the propagated error does not carry.
            tracing::warn!(
                group_id = group.value(),
                quarantined_bytes = uncertain_bytes,
                total_quarantined_bytes = device_store.quarantined_bytes(),
                available_bytes = device_store.available_bytes(),
                "withheld device capacity whose physical release could not be confirmed"
            );
            None
        }
        Err(error) => Some(error),
    }
}

/// Collects the primary failure together with every cleanup failure.
///
/// A cleanup failure never replaces the primary failure, and cleanup never
/// stops early: all owned resources are released, accounting is restored, and
/// the failure transition is attempted regardless of earlier cleanup errors.
pub(super) struct DeviceCleanup {
    primary: RuntimeError,
    release: Option<BackendError>,
    additional_release_failures: usize,
    pub(super) store: Option<DeviceStoreError>,
    pub(super) residency: Option<crate::ResidencyError>,
}

impl DeviceCleanup {
    pub(super) const fn new(primary: RuntimeError) -> Self {
        Self {
            primary,
            release: None,
            additional_release_failures: 0,
            store: None,
            residency: None,
        }
    }

    pub(super) fn absorb(&mut self, failures: ReleaseFailures) {
        if let Some((error, additional)) = failures.into_primary() {
            self.release = Some(error);
            self.additional_release_failures = additional;
        }
    }

    pub(super) fn finish(self, group: WeightGroupId) -> RuntimeError {
        if self.release.is_none() && self.store.is_none() && self.residency.is_none() {
            return self.primary;
        }
        RuntimeError::DeviceCleanup {
            group,
            detail: Box::new(DeviceCleanupFailure::new(
                Box::new(self.primary),
                self.release,
                self.additional_release_failures,
                self.store,
                self.residency,
            )),
        }
    }
}

impl<B: DeviceMemoryBackend> Drop for Runtime<B> {
    /// Drains activations before weight groups while the backend remains alive.
    ///
    /// Explicit release is attempted for each allocation; a failed release
    /// leaves that allocation live so its own `Drop` fallback runs exactly
    /// once. Nothing here can be propagated, so only genuinely unrecoverable
    /// shutdown cleanup is reported.
    fn drop(&mut self) {
        let mut reserved = self.host_rows.take();
        if let Some(mut held) = self.retained.held.take() {
            // Rows of the reservation are released below, where a failure is
            // reported.
            if let Some(reserved) = reserved.as_mut() {
                held.state.give_back_reserved(reserved);
            }
            let marks = held.mark.map(|mark| mark.into_allocations());
            for mut allocation in held
                .state
                .into_allocations()
                .into_iter()
                .chain(marks.into_iter().flatten())
            {
                let _ = self
                    .device_memory
                    .release_device_allocation(&mut allocation);
            }
        }
        for mut rows in reserved
            .into_iter()
            .flat_map(|reserved| reserved.into_allocations())
        {
            if let Err(error) = self.device_memory.release_device_allocation(&mut rows) {
                tracing::error!(
                    bytes = rows.byte_len(),
                    release = "uncertain",
                    phase = "shutdown",
                    error = %error,
                    "runtime shutdown could not confirm the release of attention rows"
                );
            }
        }
        for activation in self.activation_store.resident_ids() {
            match self.activation_store.remove(activation) {
                Ok(stored) => {
                    let mut allocations = stored.into_allocations();
                    let mut failures = ReleaseFailures::none();
                    release_activation_allocations(
                        &mut self.device_memory,
                        &mut allocations,
                        &mut failures,
                    );
                    let uncertain_bytes = failures.uncertain_bytes();
                    if let Some((error, additional)) = failures.into_primary() {
                        tracing::error!(
                            activation_id = activation.value(),
                            additional_failures = additional,
                            unconfirmed_bytes = uncertain_bytes,
                            release = "uncertain",
                            phase = "shutdown",
                            error = %error,
                            "runtime shutdown could not confirm activation release"
                        );
                    }
                }
                Err(error) => tracing::error!(
                    activation_id = activation.value(),
                    error = %error,
                    "runtime shutdown could not drain a device activation"
                ),
            }
        }
        for cache in self.kv_cache_store.resident_ids() {
            match self.kv_cache_store.remove_unchecked(cache) {
                Ok(removed) => {
                    let mut allocations = removed.into_allocations();
                    let mut failures = ReleaseFailures::none();
                    release_kv_cache_allocations(
                        &mut self.device_memory,
                        &mut allocations,
                        &mut failures,
                    );
                    let uncertain_bytes = failures.uncertain_bytes();
                    if let Some((error, additional)) = failures.into_primary() {
                        tracing::error!(
                            kv_cache_id = cache.value(),
                            additional_failures = additional,
                            unconfirmed_bytes = uncertain_bytes,
                            backend_kind = self.device_memory.device().backend().name(),
                            device_ordinal = self.device_memory.device().ordinal(),
                            release = "uncertain",
                            phase = "shutdown",
                            error = %error,
                            "runtime shutdown could not confirm KV-cache release"
                        );
                    }
                }
                Err(error) => tracing::error!(
                    kv_cache_id = cache.value(),
                    error = %error,
                    "runtime shutdown could not drain a device KV cache"
                ),
            }
        }
        self.release_embedding_row_at_shutdown();
        for group in self.weights.device_store.resident_groups() {
            match self.weights.device_store.remove_group_unchecked(group) {
                Ok(stored) => {
                    let mut allocations = stored.into_allocations();
                    let mut failures = ReleaseFailures::none();
                    release_all(&mut self.device_memory, &mut allocations, &mut failures);
                    let uncertain_bytes = failures.uncertain_bytes();
                    if let Some((error, additional)) = failures.into_primary() {
                        // The Drop fallback below may still succeed, but its
                        // result is not observable, so this is reported as
                        // possibly-leaked rather than as a confirmed leak.
                        tracing::error!(
                            group_id = group.value(),
                            additional_failures = additional,
                            unconfirmed_bytes = uncertain_bytes,
                            error = %error,
                            "runtime shutdown could not confirm release of every device allocation"
                        );
                    }
                }
                Err(error) => tracing::error!(
                    group_id = group.value(),
                    error = %error,
                    "runtime shutdown could not drain a device weight group"
                ),
            }
        }
        self.release_spares_at_shutdown();
    }
}

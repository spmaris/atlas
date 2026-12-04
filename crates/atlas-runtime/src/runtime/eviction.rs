use super::*;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ActivationEvictionOutcome {
    activation: ActivationId,
    bytes: u64,
}

impl ActivationEvictionOutcome {
    #[must_use]
    pub const fn activation(self) -> ActivationId {
        self.activation
    }

    #[must_use]
    pub const fn bytes(self) -> u64 {
        self.bytes
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HostEvictionOutcome {
    group: WeightGroupId,
    bytes: u64,
}

impl HostEvictionOutcome {
    #[must_use]
    pub const fn group(self) -> WeightGroupId {
        self.group
    }

    #[must_use]
    pub const fn bytes(self) -> u64 {
        self.bytes
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DeviceEvictionOutcome {
    group: WeightGroupId,
    bytes: u64,
}

impl DeviceEvictionOutcome {
    #[must_use]
    pub const fn group(self) -> WeightGroupId {
        self.group
    }

    #[must_use]
    pub const fn bytes(self) -> u64 {
        self.bytes
    }
}

impl<B: DeviceMemoryBackend> Runtime<B> {
    pub fn evict_activation(
        &mut self,
        activation: ActivationId,
    ) -> Result<ActivationEvictionOutcome, RuntimeError> {
        let removed = match self.activation_store.remove(activation) {
            Ok(value) => value,
            Err(source) => return Err(RuntimeError::ActivationStore { activation, source }),
        };
        let bytes = removed
            .allocations()
            .iter()
            .fold(0_u64, |total, allocation| {
                total.saturating_add(allocation.byte_len())
            });
        let removed = match self.retire_if_deferred(activation, removed, bytes) {
            Some(value) => value,
            None => return Ok(ActivationEvictionOutcome { activation, bytes }),
        };
        let mut allocations = removed.into_allocations();
        let mut failures = ReleaseFailures::none();
        release_activation_allocations(&mut self.device_memory, &mut allocations, &mut failures);
        let uncertain_bytes = failures.uncertain_bytes();
        drop(allocations);
        let store_failure = if uncertain_bytes != 0 {
            match self.activation_store.quarantine_bytes(uncertain_bytes) {
                Ok(()) => {
                    tracing::warn!(
                        activation_id = activation.value(),
                        quarantined_bytes = uncertain_bytes,
                        total_quarantined_bytes = self.activation_store.quarantined_bytes(),
                        backend_kind = self.device_memory.device().backend().name(),
                        device_ordinal = self.device_memory.device().ordinal(),
                        release = "uncertain",
                        phase = "eviction",
                        result = "failed",
                        "withheld activation capacity after eviction release failure"
                    );
                    None
                }
                Err(source) => Some(source),
            }
        } else {
            None
        };
        match (failures.into_primary(), store_failure) {
            (Some((source, additional_failures)), Some(store)) => {
                Err(RuntimeError::ActivationCleanup {
                    activation,
                    primary: Box::new(RuntimeError::ActivationRelease {
                        activation,
                        additional_failures,
                        source,
                    }),
                    release: None,
                    additional_release_failures: 0,
                    store: Some(Box::new(store)),
                    additional_store_failures: 0,
                })
            }
            (Some((source, additional_failures)), None) => Err(RuntimeError::ActivationRelease {
                activation,
                additional_failures,
                source,
            }),
            (None, Some(source)) => Err(RuntimeError::ActivationStore { activation, source }),
            (None, None) => Ok(ActivationEvictionOutcome { activation, bytes }),
        }
    }

    /// Bytes of payload buffer windows retained for reuse by later host loads.
    /// Bounded by a fixed cap and not part of the host store's accounting.
    #[must_use]
    pub fn payload_pool_bytes(&self) -> usize {
        self.payloads.pool_bytes()
    }

    #[must_use]
    pub fn payload_buffers_recycled(&self) -> u64 {
        self.payloads.buffers_recycled()
    }

    pub fn evict_host_group(
        &mut self,
        group: WeightGroupId,
    ) -> Result<HostEvictionOutcome, RuntimeError> {
        self.evict_host_group_inner(group, true)
    }

    /// Host-copy release: like `evict_host_group`, but the buffers are freed
    /// rather than pooled, since released (non-routed) groups have window
    /// sizes no routed read ever takes and would only fill the pool's bound.
    pub(super) fn release_host_group(
        &mut self,
        group: WeightGroupId,
    ) -> Result<HostEvictionOutcome, RuntimeError> {
        self.evict_host_group_inner(group, false)
    }

    fn evict_host_group_inner(
        &mut self,
        group: WeightGroupId,
        pool_buffers: bool,
    ) -> Result<HostEvictionOutcome, RuntimeError> {
        let expected = match self.weights.expected_groups.get(&group) {
            Some(value) => value,
            None => return Err(RuntimeError::UnknownWeightGroup { group }),
        };
        let state = match self.weights.residency.state(group) {
            Some(value) => value,
            None => return Err(RuntimeError::UnknownWeightGroup { group }),
        };
        match state.host() {
            TierState::Resident => {}
            TierState::Absent if self.weights.host_store.group(group).is_some() => {
                return Err(RuntimeError::HostStoreResidencyMismatch {
                    group,
                    host: TierState::Absent,
                    store_present: true,
                });
            }
            host => return Err(RuntimeError::HostStateNotReady { group, host }),
        }
        match self
            .weights
            .residency
            .apply(group, ResidencyTransition::BeginHostEviction)
        {
            Ok(()) => {}
            Err(source) => return Err(RuntimeError::Residency(source)),
        }
        tracing::info!(
            group_id = group.value(),
            bytes = expected.byte_len,
            "starting host weight-group eviction"
        );
        let removed = match self.weights.host_store.remove_complete_group(
            group,
            &expected.tensor_ids,
            expected.byte_len,
        ) {
            Ok(value) => value,
            Err(source) => {
                let primary = RuntimeError::HostStore { group, source };
                return Err(fail_host_eviction(
                    &mut self.weights.residency,
                    group,
                    primary,
                ));
            }
        };
        let removed_bytes = removed.byte_len();
        // The bytes are accounted as evicted either way; pooled eviction hands
        // the buffers to the pool (which drops whatever exceeds its bound),
        // release frees them.
        for buffer in removed.into_payload_buffers() {
            if pool_buffers {
                self.payloads.pool.give(buffer);
            }
        }
        match self
            .weights
            .residency
            .apply(group, ResidencyTransition::CompleteHostEviction)
        {
            Ok(()) => {
                tracing::info!(
                    group_id = group.value(),
                    evicted_bytes = removed_bytes,
                    resident_bytes = self.weights.host_store.resident_bytes(),
                    "completed host weight-group eviction"
                );
                Ok(HostEvictionOutcome {
                    group,
                    bytes: removed_bytes,
                })
            }
            Err(source) => {
                let primary = RuntimeError::Residency(source);
                Err(fail_host_eviction(
                    &mut self.weights.residency,
                    group,
                    primary,
                ))
            }
        }
    }

    pub fn evict_device_group(
        &mut self,
        group: WeightGroupId,
    ) -> Result<DeviceEvictionOutcome, RuntimeError> {
        self.evict_device_group_inner(group, false)
    }

    /// Eviction for the capacity-pressure loop: the victim's allocations become
    /// spares for the next upload instead of being released (bounded; the
    /// excess is released here).
    pub(super) fn evict_device_group_for_reuse(
        &mut self,
        group: WeightGroupId,
    ) -> Result<DeviceEvictionOutcome, RuntimeError> {
        self.evict_device_group_inner(group, true)
    }

    fn evict_device_group_inner(
        &mut self,
        group: WeightGroupId,
        hand_over: bool,
    ) -> Result<DeviceEvictionOutcome, RuntimeError> {
        let started = Instant::now();
        let backend_kind = self.device_memory.device().backend().name();
        let device_ordinal = self.device_memory.device().ordinal();
        let expected = match self.weights.expected_groups.get(&group) {
            Some(value) => value,
            None => return Err(RuntimeError::UnknownWeightGroup { group }),
        };
        let state = match self.weights.residency.state(group) {
            Some(value) => value,
            None => return Err(RuntimeError::UnknownWeightGroup { group }),
        };
        match state.device() {
            TierState::Resident => {}
            TierState::Absent if self.weights.device_store.group(group).is_some() => {
                return Err(RuntimeError::DeviceStoreResidencyMismatch {
                    group,
                    device: TierState::Absent,
                    store_present: true,
                });
            }
            device => return Err(RuntimeError::DeviceStateNotReady { group, device }),
        }
        match self
            .weights
            .residency
            .apply(group, ResidencyTransition::BeginDeviceEviction)
        {
            Ok(()) => {}
            Err(source) => return Err(RuntimeError::Residency(source)),
        }
        tracing::info!(
            group_id = group.value(),
            bytes = expected.byte_len,
            "starting device weight-group eviction"
        );
        let removed = match self.weights.device_store.remove_complete_group(
            group,
            &expected.tensor_ids,
            expected.byte_len,
        ) {
            Ok(value) => value,
            Err(source) => {
                let primary = RuntimeError::DeviceStore { group, source };
                return Err(fail_device_eviction(
                    &mut self.weights.residency,
                    group,
                    primary,
                ));
            }
        };
        let evicted_bytes = removed.allocation_bytes();
        let mut allocations = removed.into_allocations();
        if hand_over {
            allocations = self.keep_spares(allocations);
        }
        let mut failures = ReleaseFailures::none();
        release_all(&mut self.device_memory, &mut allocations, &mut failures);
        // Any allocation whose explicit release failed is still live here and
        // receives exactly one Drop fallback as this vector is dropped.
        let uncertain_bytes = failures.uncertain_bytes();
        drop(allocations);
        // `remove_complete_group` already returned these bytes to the pool. Any
        // whose release did not confirm must be withheld again immediately.
        let quarantine_failure =
            quarantine_uncertain_bytes(&mut self.weights.device_store, group, uncertain_bytes);
        if let Some((source, additional)) = failures.into_primary() {
            let primary = RuntimeError::DeviceRelease {
                group,
                additional_failures: additional,
                source,
            };
            let failed = fail_device_eviction(&mut self.weights.residency, group, primary);
            return Err(match quarantine_failure {
                Some(store) => RuntimeError::DeviceCleanup {
                    group,
                    detail: Box::new(DeviceCleanupFailure::new(
                        Box::new(failed),
                        None,
                        0,
                        Some(store),
                        None,
                    )),
                },
                None => failed,
            });
        }
        match self
            .weights
            .residency
            .apply(group, ResidencyTransition::CompleteDeviceEviction)
        {
            Ok(()) => {
                tracing::info!(
                    group_id = group.value(),
                    evicted_bytes = evicted_bytes,
                    resident_bytes = self.weights.device_store.resident_bytes(),
                    backend_kind = backend_kind,
                    device_ordinal = device_ordinal,
                    elapsed_microseconds = elapsed_microseconds(started),
                    "completed device weight-group eviction"
                );
                Ok(DeviceEvictionOutcome {
                    group,
                    bytes: evicted_bytes,
                })
            }
            Err(source) => {
                let primary = RuntimeError::Residency(source);
                Err(fail_device_eviction(
                    &mut self.weights.residency,
                    group,
                    primary,
                ))
            }
        }
    }

    pub fn recover_host_group(&mut self, group: WeightGroupId) -> Result<(), RuntimeError> {
        if !self.weights.expected_groups.contains_key(&group) {
            return Err(RuntimeError::UnknownWeightGroup { group });
        }
        let state = match self.weights.residency.state(group) {
            Some(value) => value,
            None => return Err(RuntimeError::UnknownWeightGroup { group }),
        };
        let store_present = self.weights.host_store.group(group).is_some();
        let reservation_group = self.weights.host_store.reservation_group();
        if store_present || reservation_group.is_some() {
            return Err(RuntimeError::HostRecoveryStoreMismatch {
                group,
                store_present,
                reservation_group,
            });
        }
        if !matches!(state.host(), TierState::Failed(_)) {
            return Err(RuntimeError::HostStateNotReady {
                group,
                host: state.host(),
            });
        }
        match self
            .weights
            .residency
            .apply(group, ResidencyTransition::RecoverHost)
        {
            Ok(()) => Ok(()),
            Err(source) => Err(RuntimeError::Residency(source)),
        }
    }

    /// Returns a failed device tier to `Absent` so it may be retried.
    ///
    /// Recovery is deliberately guarded rather than automatic: it refuses to
    /// run while the store still owns buffers or a reservation is active,
    /// because that would hide a real ownership leak behind a state reset.
    pub fn recover_device_group(&mut self, group: WeightGroupId) -> Result<(), RuntimeError> {
        if !self.weights.expected_groups.contains_key(&group) {
            return Err(RuntimeError::UnknownWeightGroup { group });
        }
        let state = match self.weights.residency.state(group) {
            Some(value) => value,
            None => return Err(RuntimeError::UnknownWeightGroup { group }),
        };
        let store_present = self.weights.device_store.group(group).is_some();
        let reservation_group = self.weights.device_store.reservation_group();
        if store_present || reservation_group.is_some() {
            return Err(RuntimeError::DeviceRecoveryStoreMismatch {
                group,
                store_present,
                reservation_group,
            });
        }
        if !matches!(state.device(), TierState::Failed(_)) {
            return Err(RuntimeError::DeviceStateNotReady {
                group,
                device: state.device(),
            });
        }
        match self
            .weights
            .residency
            .apply(group, ResidencyTransition::RecoverDevice)
        {
            Ok(()) => Ok(()),
            Err(source) => Err(RuntimeError::Residency(source)),
        }
    }
}

fn fail_device_eviction(
    residency: &mut ResidencyManager,
    group: WeightGroupId,
    primary: RuntimeError,
) -> RuntimeError {
    match residency.apply(
        group,
        ResidencyTransition::FailDevice(FailureKind::Eviction),
    ) {
        Ok(()) => primary,
        Err(cleanup) => RuntimeError::DeviceCleanup {
            group,
            detail: Box::new(DeviceCleanupFailure::new(
                Box::new(primary),
                None,
                0,
                None,
                Some(cleanup),
            )),
        },
    }
}

fn fail_host_eviction(
    residency: &mut ResidencyManager,
    group: WeightGroupId,
    primary: RuntimeError,
) -> RuntimeError {
    match residency.apply(group, ResidencyTransition::FailHost(FailureKind::Eviction)) {
        Ok(()) => primary,
        Err(cleanup) => RuntimeError::HostEvictionResidencyCleanup {
            group,
            primary: Box::new(primary),
            cleanup,
        },
    }
}

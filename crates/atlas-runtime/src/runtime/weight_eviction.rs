//! Opt-in eviction of routed expert weight groups under capacity pressure.

use super::*;

#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum WeightEvictionPolicy {
    #[default]
    Refuse,
    /// Evict the least recently used unprotected routed groups until the
    /// refused group fits; ties break by ascending group id.
    LeastRecentlyUsed,
}

#[derive(Default)]
pub(super) struct WeightEvictionState {
    policy: WeightEvictionPolicy,
    routed: BTreeSet<WeightGroupId>,
    protected: BTreeSet<WeightGroupId>,
    stamps: BTreeMap<WeightGroupId, u64>,
    clock: u64,
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum Tier {
    Device,
    Host,
}

impl<B: DeviceMemoryBackend> Runtime<B> {
    #[must_use]
    pub fn with_weight_eviction(mut self, policy: WeightEvictionPolicy) -> Self {
        let mut required = BTreeSet::new();
        let mut candidates = BTreeSet::new();
        for operation in self.plan.operations() {
            required.extend(operation.required_weight_groups());
            if let Some(routed) = operation.routed_weight_groups() {
                candidates.extend(routed.candidates());
            }
        }
        self.weight_eviction.policy = policy;
        self.weight_eviction.routed = candidates.difference(&required).copied().collect();
        self
    }

    #[must_use]
    pub const fn weight_eviction_policy(&self) -> WeightEvictionPolicy {
        self.weight_eviction.policy
    }

    pub(super) fn protect_weight_groups(
        &mut self,
        groups: impl IntoIterator<Item = WeightGroupId>,
    ) {
        self.weight_eviction.protected = groups.into_iter().collect();
    }

    pub(super) fn host_admission_bound(&self) -> u64 {
        let mut bound = self.host_store.available_bytes();
        if self.weight_eviction.policy != WeightEvictionPolicy::LeastRecentlyUsed {
            return bound;
        }
        for group in &self.weight_eviction.routed {
            if self.weight_eviction.protected.contains(group) {
                continue;
            }
            if let Some(resident) = self.host_store.group(*group) {
                bound = bound.saturating_add(resident.byte_len());
            }
        }
        bound
    }

    pub(super) fn clear_weight_protection(&mut self) {
        self.weight_eviction.protected.clear();
    }

    pub(super) fn touch_weight_group(&mut self, group: WeightGroupId) {
        let state = &mut self.weight_eviction;
        if state.policy != WeightEvictionPolicy::LeastRecentlyUsed {
            return;
        }
        state.clock = state.clock.saturating_add(1);
        state.stamps.insert(group, state.clock);
    }

    pub(super) fn ensure_device_group_measured(
        &mut self,
        group: WeightGroupId,
        operation_index: usize,
        execution: atlas_core::ExecutionContext,
        measurements: &mut crate::PreparationMeasurements,
    ) -> Result<SchedulerActionOutcome, RuntimeError> {
        loop {
            let error = match self.ensure_device_group_once(
                group,
                operation_index,
                execution,
                measurements,
            ) {
                Err(error @ RuntimeError::InsufficientDeviceCapacity { required, .. })
                    if self.weight_eviction.policy == WeightEvictionPolicy::LeastRecentlyUsed
                        && required <= self.device_store.capacity().bytes() =>
                {
                    error
                }
                other => {
                    if other.is_ok() {
                        self.touch_weight_group(group);
                    }
                    return other;
                }
            };
            let eviction_started = Instant::now();
            let victim = match self.choose_victim(Tier::Device, group) {
                Some(value) => value,
                None => return Err(error),
            };
            let evicted = self.evict_device_group(victim);
            crate::observability::add_elapsed(
                &mut measurements.eviction_nanoseconds,
                eviction_started,
                &mut measurements.measurement_saturated,
            );
            match evicted {
                Ok(_) => {}
                Err(source) => return Err(source),
            }
            crate::observability::add(
                &mut measurements.device_evictions,
                1,
                &mut measurements.measurement_saturated,
            );
        }
    }

    pub(super) fn ensure_host_group_measured(
        &mut self,
        group: WeightGroupId,
        operation_index: usize,
        execution: atlas_core::ExecutionContext,
        measurements: &mut crate::PreparationMeasurements,
    ) -> Result<SchedulerActionOutcome, RuntimeError> {
        loop {
            let error = match self.ensure_host_group_once(
                group,
                operation_index,
                execution,
                measurements,
            ) {
                Err(error @ RuntimeError::InsufficientHostCapacity { required, .. })
                    if self.weight_eviction.policy == WeightEvictionPolicy::LeastRecentlyUsed
                        && required <= self.host_store.capacity().bytes() =>
                {
                    error
                }
                other => {
                    if other.is_ok() {
                        self.touch_weight_group(group);
                    }
                    return other;
                }
            };
            let eviction_started = Instant::now();
            let victim = match self.choose_victim(Tier::Host, group) {
                Some(value) => value,
                None => return Err(error),
            };
            let evicted = self.evict_host_group(victim);
            crate::observability::add_elapsed(
                &mut measurements.eviction_nanoseconds,
                eviction_started,
                &mut measurements.measurement_saturated,
            );
            match evicted {
                Ok(_) => {}
                Err(source) => return Err(source),
            }
            crate::observability::add(
                &mut measurements.host_evictions,
                1,
                &mut measurements.measurement_saturated,
            );
        }
    }

    fn choose_victim(&self, tier: Tier, wanted: WeightGroupId) -> Option<WeightGroupId> {
        let state = &self.weight_eviction;
        let mut best: Option<(u64, WeightGroupId)> = None;
        for &group in &state.routed {
            if group == wanted || state.protected.contains(&group) {
                continue;
            }
            let Some(residency) = self.residency.state(group) else {
                continue;
            };
            match tier {
                Tier::Device => {
                    if residency.device() != TierState::Resident {
                        continue;
                    }
                }
                Tier::Host => {
                    if residency.host() != TierState::Resident {
                        continue;
                    }
                    if matches!(residency.device(), TierState::Loading | TierState::Evicting) {
                        continue;
                    }
                }
            }
            let key = (state.stamps.get(&group).copied().unwrap_or(0), group);
            if best.is_none_or(|current| key < current) {
                best = Some(key);
            }
        }
        best.map(|(_, group)| group)
    }
}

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
    host_released: BTreeSet<WeightGroupId>,
    protected: BTreeSet<WeightGroupId>,
    stamps: BTreeMap<WeightGroupId, u64>,
    clock: u64,
    device_recency: BTreeSet<(u64, WeightGroupId)>,
    host_recency: BTreeSet<(u64, WeightGroupId)>,
}

impl WeightEvictionState {
    fn recency(&self, tier: Tier) -> &BTreeSet<(u64, WeightGroupId)> {
        match tier {
            Tier::Device => &self.device_recency,
            Tier::Host => &self.host_recency,
        }
    }

    fn index_resident(&mut self, tier: Tier, group: WeightGroupId) {
        if !self.routed.contains(&group) {
            return;
        }
        let key = (self.stamps.get(&group).copied().unwrap_or(0), group);
        match tier {
            Tier::Device => self.device_recency.insert(key),
            Tier::Host => self.host_recency.insert(key),
        };
    }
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
        let mut host_read = BTreeSet::new();
        let mut candidates = BTreeSet::new();
        for operation in self.plan.operations() {
            required.extend(operation.required_weight_groups());
            if matches!(operation.kind(), atlas_core::OperationKind::Routing { .. })
                && operation
                    .routing()
                    .is_some_and(crate::scheduler::router_reads_host_data)
            {
                host_read.extend(operation.required_weight_groups());
            }
            if let Some(routed) = operation.routed_weight_groups() {
                candidates.extend(routed.candidates());
            }
        }
        self.weight_eviction.policy = policy;
        self.weight_eviction.routed = candidates.difference(&required).copied().collect();
        self.weight_eviction.host_released = if policy == WeightEvictionPolicy::LeastRecentlyUsed {
            required.difference(&host_read).copied().collect()
        } else {
            BTreeSet::new()
        };
        self.weight_eviction.device_recency.clear();
        self.weight_eviction.host_recency.clear();
        let routed: Vec<WeightGroupId> = self.weight_eviction.routed.iter().copied().collect();
        for group in routed {
            if let Some(state) = self.residency.state(group) {
                if state.device() == TierState::Resident {
                    self.weight_eviction.index_resident(Tier::Device, group);
                }
                if state.host() == TierState::Resident {
                    self.weight_eviction.index_resident(Tier::Host, group);
                }
            }
        }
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

    pub(super) fn host_admission_bound(&self, wanted: u64) -> u64 {
        let mut bound = self.host_store.available_bytes();
        if bound >= wanted || self.weight_eviction.policy != WeightEvictionPolicy::LeastRecentlyUsed
        {
            return bound;
        }
        for resident in self.host_store.groups() {
            let group = resident.group_id();
            if !self.weight_eviction.routed.contains(&group)
                || self.weight_eviction.protected.contains(&group)
            {
                continue;
            }
            bound = bound.saturating_add(resident.byte_len());
            if bound >= wanted {
                break;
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
        let old = state.stamps.insert(group, state.clock).unwrap_or(0);
        for set in [&mut state.device_recency, &mut state.host_recency] {
            if set.remove(&(old, group)) {
                set.insert((state.clock, group));
            }
        }
    }

    pub(super) fn ensure_device_group_measured(
        &mut self,
        group: WeightGroupId,
        operation_index: usize,
        execution: atlas_core::ExecutionContext,
        measurements: &mut crate::PreparationMeasurements,
    ) -> Result<SchedulerActionOutcome, RuntimeError> {
        if self.device_store.group(group).is_none() {
            // Staging overwrites or frees device weights: every deferred
            // launch must have finished first.
            match self.flush_before_staging(operation_index) {
                Ok(()) => {}
                Err(error) => return Err(error),
            }
        }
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
                        if self.weight_eviction.policy == WeightEvictionPolicy::LeastRecentlyUsed {
                            self.weight_eviction.index_resident(Tier::Device, group);
                        }
                        match self.release_host_copy_after_device(group, measurements) {
                            Ok(()) => {}
                            Err(source) => return Err(source),
                        }
                    }
                    return other;
                }
            };
            let eviction_started = Instant::now();
            let victim = match self.choose_victim(Tier::Device, group) {
                Some(value) => value,
                None => return Err(error),
            };
            let evicted = self.evict_device_group_for_reuse(victim);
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

    fn release_host_copy_after_device(
        &mut self,
        group: WeightGroupId,
        measurements: &mut crate::PreparationMeasurements,
    ) -> Result<(), RuntimeError> {
        if !self.weight_eviction.host_released.contains(&group) {
            return Ok(());
        }
        let releasable = self
            .residency
            .state(group)
            .is_some_and(|s| s.device() == TierState::Resident && s.host() == TierState::Resident);
        if !releasable {
            return Ok(());
        }
        let started = Instant::now();
        let released = self.release_host_group(group);
        crate::observability::add_elapsed(
            &mut measurements.eviction_nanoseconds,
            started,
            &mut measurements.measurement_saturated,
        );
        match released {
            Ok(_) => Ok(()),
            Err(source) => Err(source),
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
                        if self.weight_eviction.policy == WeightEvictionPolicy::LeastRecentlyUsed {
                            self.weight_eviction.index_resident(Tier::Host, group);
                        }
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

    fn choose_victim(&mut self, tier: Tier, wanted: WeightGroupId) -> Option<WeightGroupId> {
        let state = &self.weight_eviction;
        let mut stale = Vec::new();
        let mut found = None;
        for &(stamp, group) in state.recency(tier) {
            if group == wanted || state.protected.contains(&group) {
                continue;
            }
            let Some(residency) = self.residency.state(group) else {
                continue;
            };
            let tier_state = match tier {
                Tier::Device => residency.device(),
                Tier::Host => residency.host(),
            };
            match tier_state {
                TierState::Resident => {}
                TierState::Absent | TierState::Failed(_) => {
                    stale.push((stamp, group));
                    continue;
                }
                TierState::Loading | TierState::Evicting => continue,
            }
            if tier == Tier::Host
                && matches!(residency.device(), TierState::Loading | TierState::Evicting)
            {
                continue;
            }
            found = Some(group);
            break;
        }
        for key in stale {
            match tier {
                Tier::Device => self.weight_eviction.device_recency.remove(&key),
                Tier::Host => self.weight_eviction.host_recency.remove(&key),
            };
        }
        if found.is_some() {
            return found;
        }
        let scanned = self.scan_for_victim(tier, wanted)?;
        self.weight_eviction.index_resident(tier, scanned);
        Some(scanned)
    }

    /// Reference selection over every routed group; the index must agree.
    fn scan_for_victim(&self, tier: Tier, wanted: WeightGroupId) -> Option<WeightGroupId> {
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

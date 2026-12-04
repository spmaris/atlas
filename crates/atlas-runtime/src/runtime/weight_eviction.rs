//! Opt-in eviction of routed expert weight groups under capacity pressure.

use super::weight_residency::WeightResidency;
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
pub(super) enum Tier {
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
        self.weights.eviction.policy = policy;
        self.weights.eviction.routed = candidates.difference(&required).copied().collect();
        self.weights.eviction.host_released = if policy == WeightEvictionPolicy::LeastRecentlyUsed {
            required.difference(&host_read).copied().collect()
        } else {
            BTreeSet::new()
        };
        self.weights.eviction.device_recency.clear();
        self.weights.eviction.host_recency.clear();
        let routed: Vec<WeightGroupId> = self.weights.eviction.routed.iter().copied().collect();
        for group in routed {
            if let Some(state) = self.weights.residency.state(group) {
                if state.device() == TierState::Resident {
                    self.weights.eviction.index_resident(Tier::Device, group);
                }
                if state.host() == TierState::Resident {
                    self.weights.eviction.index_resident(Tier::Host, group);
                }
            }
        }
        self
    }

    #[must_use]
    pub const fn weight_eviction_policy(&self) -> WeightEvictionPolicy {
        self.weights.weight_eviction_policy()
    }

    pub(super) fn ensure_weight_group(
        &mut self,
        tier: Tier,
        group: WeightGroupId,
        operation_index: usize,
        execution: atlas_core::ExecutionContext,
        measurements: &mut crate::PreparationMeasurements,
    ) -> Result<SchedulerActionOutcome, RuntimeError> {
        if tier == Tier::Device && self.weights.device_store.group(group).is_none() {
            // Staging overwrites or frees device weights: every deferred
            // launch must have finished first.
            match self.flush_before_staging(operation_index) {
                Ok(()) => {}
                Err(error) => return Err(error),
            }
        }
        let mut evicted = false;
        loop {
            let result = match tier {
                Tier::Device => {
                    self.ensure_device_group_once(group, operation_index, execution, measurements)
                }
                Tier::Host => {
                    self.ensure_host_group_once(group, operation_index, execution, measurements)
                }
            };
            let retry = match &result {
                Err(error)
                    if !evicted
                        && self.weights.eviction.policy
                            == WeightEvictionPolicy::LeastRecentlyUsed =>
                {
                    self.retryable_refusal(tier, error)
                }
                _ => None,
            };
            let (error, required) = match (retry, result) {
                (Some(required), Err(error)) => (error, required),
                (_, other) => {
                    if other.is_ok() {
                        self.weights.touch_weight_group(group);
                        if self.weights.eviction.policy == WeightEvictionPolicy::LeastRecentlyUsed {
                            self.weights.eviction.index_resident(tier, group);
                        }
                        if tier == Tier::Device {
                            self.release_host_copy_after_device(group, measurements);
                        }
                    }
                    return other;
                }
            };
            let deficit = self.capacity_deficit(tier, required);
            match self.evict_victims(tier, group, deficit, measurements) {
                Ok(true) => evicted = true,
                Ok(false) => return Err(error),
                Err(source) => return Err(source),
            }
        }
    }

    /// The `required` bytes of a refusal of `tier`'s own capacity that eviction
    /// could answer, that is one whose group fits the empty tier; `None` for
    /// any other error, including the other tier's capacity refusal.
    fn retryable_refusal(&self, tier: Tier, error: &RuntimeError) -> Option<u64> {
        match (tier, error) {
            (Tier::Device, RuntimeError::InsufficientDeviceCapacity { required, .. })
                if *required <= self.weights.device_store.capacity().bytes() =>
            {
                Some(*required)
            }
            (Tier::Host, RuntimeError::InsufficientHostCapacity { required, .. })
                if *required <= self.weights.host_store.capacity().bytes() =>
            {
                Some(*required)
            }
            _ => None,
        }
    }

    fn capacity_deficit(&self, tier: Tier, required: u64) -> u64 {
        match tier {
            Tier::Device => {
                // The refusal compared resident + quarantined + required with
                // the capacity. Held spares never add to it: they fit beside
                // the resident bytes, and a victim's bytes leave the resident
                // count whether they become spares or are released.
                let store = &self.weights.device_store;
                store
                    .resident_bytes()
                    .saturating_add(store.quarantined_bytes())
                    .saturating_add(required)
                    .saturating_sub(store.capacity().bytes())
            }
            Tier::Host => {
                // The host refusal compared resident + required with the
                // capacity.
                let store = &self.weights.host_store;
                store
                    .resident_bytes()
                    .saturating_add(required)
                    .saturating_sub(store.capacity().bytes())
            }
        }
    }

    fn release_host_copy_after_device(
        &mut self,
        group: WeightGroupId,
        measurements: &mut crate::PreparationMeasurements,
    ) {
        if !self.weights.eviction.host_released.contains(&group) {
            return;
        }
        let releasable =
            self.weights.residency.state(group).is_some_and(|s| {
                s.device() == TierState::Resident && s.host() == TierState::Resident
            });
        if !releasable {
            return;
        }
        let started = Instant::now();
        let released = self.release_host_group(group);
        crate::observability::add_elapsed(
            &mut measurements.eviction_nanoseconds,
            started,
            &mut measurements.measurement_saturated,
        );
        match released {
            Ok(_) => {}
            Err(error) => tracing::warn!(
                group_id = group.value(),
                host_state = ?self.weights.residency.state(group).map(ResidencyState::host),
                error = %error,
                "host-copy release after the device transfer failed; the device load stands"
            ),
        }
    }

    fn evict_victims(
        &mut self,
        tier: Tier,
        wanted: WeightGroupId,
        deficit: u64,
        measurements: &mut crate::PreparationMeasurements,
    ) -> Result<bool, RuntimeError> {
        let started = Instant::now();
        let mut victims = Vec::new();
        let mut freed = 0_u64;
        while freed < deficit {
            let Some(victim) = self.weights.choose_victim(tier, wanted, &victims) else {
                return Ok(false);
            };
            let bytes = match tier {
                Tier::Device => self
                    .weights
                    .device_store
                    .group(victim)
                    .map_or(0, crate::DeviceWeightGroup::allocation_bytes),
                Tier::Host => self
                    .weights
                    .host_store
                    .group(victim)
                    .map_or(0, crate::HostWeightGroup::byte_len),
            };
            freed = freed.saturating_add(bytes);
            victims.push(victim);
        }
        for victim in victims {
            let result = match tier {
                Tier::Device => self.evict_device_group_for_reuse(victim).map(|_| ()),
                Tier::Host => self.evict_host_group(victim).map(|_| ()),
            };
            match result {
                Ok(()) => {}
                Err(source) => {
                    crate::observability::add_elapsed(
                        &mut measurements.eviction_nanoseconds,
                        started,
                        &mut measurements.measurement_saturated,
                    );
                    return Err(source);
                }
            }
            let counter = match tier {
                Tier::Device => &mut measurements.device_evictions,
                Tier::Host => &mut measurements.host_evictions,
            };
            crate::observability::add(counter, 1, &mut measurements.measurement_saturated);
        }
        crate::observability::add_elapsed(
            &mut measurements.eviction_nanoseconds,
            started,
            &mut measurements.measurement_saturated,
        );
        Ok(true)
    }
}

impl<A> WeightResidency<A> {
    #[must_use]
    pub(super) const fn weight_eviction_policy(&self) -> WeightEvictionPolicy {
        self.eviction.policy
    }

    pub(super) fn protect_weight_groups(
        &mut self,
        groups: impl IntoIterator<Item = WeightGroupId>,
    ) {
        self.eviction.protected = groups.into_iter().collect();
    }

    pub(super) fn host_admission_bound(&self, wanted: u64) -> u64 {
        let mut bound = self.host_store.available_bytes();
        if bound >= wanted || self.eviction.policy != WeightEvictionPolicy::LeastRecentlyUsed {
            return bound;
        }
        for resident in self.host_store.groups() {
            let group = resident.group_id();
            if !self.eviction.routed.contains(&group) || self.eviction.protected.contains(&group) {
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
        self.eviction.protected.clear();
    }

    pub(super) fn touch_weight_group(&mut self, group: WeightGroupId) {
        let state = &mut self.eviction;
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

    fn choose_victim(
        &mut self,
        tier: Tier,
        wanted: WeightGroupId,
        chosen: &[WeightGroupId],
    ) -> Option<WeightGroupId> {
        let state = &self.eviction;
        let mut stale = Vec::new();
        let mut found = None;
        for &(stamp, group) in state.recency(tier) {
            if group == wanted || state.protected.contains(&group) || chosen.contains(&group) {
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
                Tier::Device => self.eviction.device_recency.remove(&key),
                Tier::Host => self.eviction.host_recency.remove(&key),
            };
        }
        if found.is_some() {
            return found;
        }
        let scanned = match self.scan_for_victim(tier, wanted, chosen) {
            Some(value) => value,
            None => return None,
        };
        self.eviction.index_resident(tier, scanned);
        Some(scanned)
    }

    /// Reference selection over every routed group; the index must agree.
    fn scan_for_victim(
        &self,
        tier: Tier,
        wanted: WeightGroupId,
        chosen: &[WeightGroupId],
    ) -> Option<WeightGroupId> {
        let state = &self.eviction;
        let mut best: Option<(u64, WeightGroupId)> = None;
        for &group in &state.routed {
            if group == wanted || state.protected.contains(&group) || chosen.contains(&group) {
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

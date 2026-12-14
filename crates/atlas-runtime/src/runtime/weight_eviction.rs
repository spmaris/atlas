//! Opt-in eviction of routed expert weight groups under capacity pressure.
//!
//! Capacity refusal stays ordinary backpressure. With
//! an evicting `WeightEvictionPolicy` the routed preparation path
//! answers a refusal by choosing every unprotected routed victim it needs
//! first, then evicting them through the same explicit eviction functions
//! callers already use; if the victims cannot free enough, none is evicted.

use super::weight_ordering::EvictionOrder;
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
    /// Evict the unprotected routed groups with the lowest exponentially
    /// decayed use count until the refused group fits; a group never used
    /// goes first, ties break by ascending group id. One routing decision
    /// counts as one use of each routed group it selects.
    DecayedFrequency,
}

impl WeightEvictionPolicy {
    #[must_use]
    pub const fn evicts(self) -> bool {
        matches!(self, Self::LeastRecentlyUsed | Self::DecayedFrequency)
    }
}

#[derive(Default)]
pub(super) struct WeightEvictionState {
    policy: WeightEvictionPolicy,
    routed: BTreeSet<WeightGroupId>,
    /// Under eviction: required groups whose host copy no execution reads, so it is
    /// released once the group is device-resident. Empty under `Refuse`.
    host_released: BTreeSet<WeightGroupId>,
    protected: BTreeSet<WeightGroupId>,
    order: EvictionOrder,
    /// Every routed group is device resident and stays so: nothing routed is
    /// a victim and decisions record no use.
    routed_resident: bool,
}

impl WeightEvictionState {
    fn index_resident(&mut self, tier: Tier, group: WeightGroupId) {
        if self.routed.contains(&group) {
            self.order.index(tier, group);
        }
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
        let mut candidates = BTreeSet::new();
        for operation in self.plan.operations() {
            required.extend(operation.required_weight_groups());
            if let Some(routed) = operation.routed_weight_groups() {
                candidates.extend(routed.candidates());
            }
        }
        let host_read = super::host_staging::host_read_groups(&self.plan);
        self.weights.eviction.policy = policy;
        self.weights.eviction.routed = candidates.difference(&required).copied().collect();
        self.weights.eviction.host_released = if policy.evicts() {
            required.difference(&host_read).copied().collect()
        } else {
            BTreeSet::new()
        };
        self.weights.eviction.order.clear_indexes();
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

    /// Preparation of any group in `tier`. Under the policy a capacity
    /// refusal is answered once: every victim is chosen first, and they are
    /// evicted only if together they make the group fit.
    /// Otherwise the refusal is returned as is and nothing is evicted. A
    /// refusal of the other tier's capacity is never retried.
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
                Err(error) if !evicted && self.weights.eviction.policy.evicts() => {
                    self.retryable_refusal(tier, error)
                }
                _ => None,
            };
            let (error, required) = match (retry, result) {
                (Some(required), Err(error)) => (error, required),
                (_, other) => {
                    if other.is_ok() {
                        self.weights.touch_weight_group(group);
                        if self.weights.eviction.policy.evicts() {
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

    /// Under the policy, releases the host copy of a `host_released` group
    /// once both its tiers are resident. The device load has succeeded and
    /// stands whatever happens here: a failed release is reported as a
    /// warning and leaves the host tier failed.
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

    /// Evicts from `tier` the lowest-ordered victims that together free
    /// at least `deficit` bytes. The whole set is chosen before anything is
    /// evicted; `Ok(false)` means no such set exists and nothing was evicted.
    /// The victims are those the one-at-a-time selection would pick, in the
    /// same order.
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

    /// Protects every group of the decision being prepared. Replaces any
    /// earlier protection. Under `DecayedFrequency` this is also the decision
    /// that records one use of each routed group in the set.
    pub(super) fn protect_weight_groups(
        &mut self,
        groups: impl IntoIterator<Item = WeightGroupId>,
    ) {
        self.eviction.protected = groups.into_iter().collect();
        if self.eviction.policy == WeightEvictionPolicy::DecayedFrequency
            && !self.eviction.routed_resident
        {
            let state = &mut self.eviction;
            state.order.record_decision(
                state
                    .protected
                    .iter()
                    .copied()
                    .filter(|group| state.routed.contains(group)),
            );
        }
    }

    /// Upper bound on the bytes the host store could admit right now: its
    /// free space plus, under eviction, every unprotected routed host-resident
    /// group an eviction could release. Never smaller than what admission can
    /// actually achieve, so bytes read ahead within it are never refused.
    /// Exact whenever it is below `wanted`; otherwise it is some value at
    /// least `wanted`, computed only as far as `wanted`.
    pub(super) fn host_admission_bound(&self, wanted: u64) -> u64 {
        let mut bound = self.host_store.available_bytes();
        if bound >= wanted || !self.eviction.policy.evicts() {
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

    pub(super) const fn routed_resident(&self) -> bool {
        self.eviction.routed_resident
    }

    pub(super) const fn set_routed_resident(&mut self, resident: bool) {
        self.eviction.routed_resident = resident;
    }

    /// Decisions recorded so far under `DecayedFrequency`.
    pub(super) const fn decision_clock(&self) -> u64 {
        self.eviction.order.clock()
    }

    /// The decision deferred uses of the next protections replay at.
    pub(super) const fn set_decision_time(&mut self, at: Option<u64>) {
        self.eviction.order.replay_at = at;
    }

    /// Starts (`true`) or ends deferring use times; ending replays them.
    pub(super) fn defer_use_times(&mut self, defer: bool) {
        if defer {
            self.eviction.order.defer_use_times();
        } else {
            self.eviction.order.replay_deferred();
        }
    }

    pub(super) fn clear_weight_protection(&mut self) {
        self.eviction.protected.clear();
    }

    /// Under LRU, records a use of `group`. Under `DecayedFrequency` uses are
    /// recorded by the decision instead, so the key stays as it is.
    pub(super) fn touch_weight_group(&mut self, group: WeightGroupId) {
        let state = &mut self.eviction;
        if state.policy != WeightEvictionPolicy::LeastRecentlyUsed {
            return;
        }
        state.order.touch_recency(group);
    }

    /// The routed group to evict from `tier`: unprotected, resident in the
    /// tier, and legal to evict. The victim has the smallest ordering key
    /// (never-keyed groups first), then the smallest id. Residency in the
    /// other tier does not matter, except that a host victim is never one
    /// whose device copy is `Loading` or `Evicting`. Walks the tier's ordering index; if that finds nothing it
    /// falls back to a full scan and repairs the index.
    fn choose_victim(
        &mut self,
        tier: Tier,
        wanted: WeightGroupId,
        chosen: &[WeightGroupId],
    ) -> Option<WeightGroupId> {
        if self.eviction.routed_resident {
            return None;
        }
        let state = &self.eviction;
        let mut stale = Vec::new();
        let mut found = None;
        for &(stamp, group) in state.order.indexed(tier) {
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
            self.eviction.order.unindex(tier, &key);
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
            let key = (state.order.key(group), group);
            if best.is_none_or(|current| key < current) {
                best = Some(key);
            }
        }
        best.map(|(_, group)| group)
    }
}

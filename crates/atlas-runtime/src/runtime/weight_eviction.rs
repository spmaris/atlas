//! Opt-in eviction of routed expert weight groups under capacity pressure.
//!
//! Capacity refusal stays ordinary backpressure. With
//! an evicting `WeightEvictionPolicy` the routed preparation path
//! answers a refusal by choosing every unprotected routed victim it needs
//! first, then evicting them through the same explicit eviction functions
//! callers already use; if the victims cannot free enough, none is evicted.

use super::weight_ordering::EvictionOrder;
use super::*;

mod kept;
mod protection;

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
    kept: kept::KeptGroups,
    order: EvictionOrder,
    /// Every routed group is device resident and stays so: nothing routed is
    /// a victim and decisions record no use.
    routed_resident: bool,
    /// Kept groups chosen as victims, device and host, for tests.
    #[cfg(test)]
    kept_victims: [usize; 2],
    /// Groups still kept when all were given up, for tests.
    #[cfg(test)]
    kept_unreleased: usize,
    /// Keeps groups beyond half of a store, for tests.
    #[cfg(test)]
    keep_without_limit: bool,
    /// The routed groups of every counted decision, for tests.
    #[cfg(test)]
    decisions: Vec<BTreeSet<WeightGroupId>>,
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
            match self.evict_victims(tier, group, deficit, operation_index, measurements) {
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
        operation_index: usize,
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
        // A victim's allocations become spares that the next upload overwrites.
        if tier == Tier::Device
            && let Err(error) = self.wait_before_reuse(&victims, operation_index)
        {
            return Err(error);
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

#[cfg(test)]
pub(in crate::runtime) mod kept_tests;

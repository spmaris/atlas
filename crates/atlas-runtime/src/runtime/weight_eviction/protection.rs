//! Which routed groups may leave a tier, and in which order.

use super::*;
use crate::runtime::weight_residency::WeightResidency;

impl<A> WeightResidency<A> {
    #[must_use]
    pub(in crate::runtime) const fn weight_eviction_policy(&self) -> WeightEvictionPolicy {
        self.eviction.policy
    }

    /// Protects every group of the decision being prepared. Replaces any
    /// earlier protection. Under `DecayedFrequency` this is also the decision
    /// that records one use of each routed group in the set.
    pub(in crate::runtime) fn protect_weight_groups(
        &mut self,
        groups: impl IntoIterator<Item = WeightGroupId>,
    ) {
        self.eviction.protected = groups.into_iter().collect();
        let protected: Vec<WeightGroupId> = self.eviction.protected.iter().copied().collect();
        self.record_decision_uses(protected);
    }

    /// Counts one use of each routed group of one decision.
    pub(in crate::runtime) fn record_decision_uses(
        &mut self,
        groups: impl IntoIterator<Item = WeightGroupId>,
    ) {
        let state = &mut self.eviction;
        if state.policy != WeightEvictionPolicy::DecayedFrequency || state.routed_resident {
            return;
        }
        let used = groups.into_iter().collect::<BTreeSet<_>>();
        #[cfg(test)]
        state.decisions.push(used.clone());
        let routed = &state.routed;
        state
            .order
            .record_decision(used.into_iter().filter(|group| routed.contains(group)));
    }

    /// Upper bound on the bytes the host store could admit right now: its
    /// free space plus, under eviction, every unprotected routed host-resident
    /// group an eviction could release. Never smaller than what admission can
    /// actually achieve, so bytes read ahead within it are never refused.
    /// Kept groups count as releasable, as `choose_victim` falls back to them.
    /// Exact whenever it is below `wanted`; otherwise it is some value at
    /// least `wanted`, computed only as far as `wanted`.
    pub(in crate::runtime) fn host_admission_bound(&self, wanted: u64) -> u64 {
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

    pub(in crate::runtime) const fn routed_resident(&self) -> bool {
        self.eviction.routed_resident
    }

    pub(in crate::runtime) const fn set_routed_resident(&mut self, resident: bool) {
        self.eviction.routed_resident = resident;
    }

    /// Decisions recorded so far under `DecayedFrequency`.
    pub(in crate::runtime) const fn decision_clock(&self) -> u64 {
        self.eviction.order.clock()
    }

    /// The decision deferred uses of the next protections replay at.
    pub(in crate::runtime) const fn set_decision_time(&mut self, at: Option<u64>) {
        self.eviction.order.replay_at = at;
    }

    /// Starts (`true`) or ends deferring use times; ending replays them.
    pub(in crate::runtime) fn defer_use_times(&mut self, defer: bool) {
        if defer {
            self.eviction.order.defer_use_times();
        } else {
            self.eviction.order.replay_deferred();
        }
    }

    pub(in crate::runtime) fn clear_weight_protection(&mut self) {
        self.eviction.protected.clear();
    }

    /// Under LRU, records a use of `group`. Under `DecayedFrequency` uses are
    /// recorded by the decision instead, so the key stays as it is.
    pub(in crate::runtime) fn touch_weight_group(&mut self, group: WeightGroupId) {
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
    /// A group that prompt rows still need (`kept`) is chosen only when no other
    /// is left, in the same order: keeping never makes a load fail.
    pub(super) fn choose_victim(
        &mut self,
        tier: Tier,
        wanted: WeightGroupId,
        chosen: &[WeightGroupId],
    ) -> Option<WeightGroupId> {
        if self.eviction.routed_resident {
            return None;
        }
        match self.choose_among(tier, wanted, chosen, false) {
            Some(victim) => Some(victim),
            None if self.eviction.kept.any(tier) => {
                let victim = self.choose_among(tier, wanted, chosen, true);
                #[cfg(test)]
                {
                    let slot = usize::from(tier == Tier::Host);
                    self.eviction.kept_victims[slot] += usize::from(victim.is_some());
                }
                victim
            }
            None => None,
        }
    }

    /// `choose_victim` with or without the kept groups.
    fn choose_among(
        &mut self,
        tier: Tier,
        wanted: WeightGroupId,
        chosen: &[WeightGroupId],
        kept: bool,
    ) -> Option<WeightGroupId> {
        let state = &self.eviction;
        let mut stale = Vec::new();
        let mut found = None;
        for &(stamp, group) in state.order.indexed(tier) {
            if group == wanted || state.protected.contains(&group) || chosen.contains(&group) {
                continue;
            }
            if !kept && state.kept.holds(tier, group) {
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
        let scanned = match self.scan_for_victim(tier, wanted, chosen, kept) {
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
        kept: bool,
    ) -> Option<WeightGroupId> {
        let state = &self.eviction;
        let mut best: Option<(u64, WeightGroupId)> = None;
        for &group in &state.routed {
            if group == wanted || state.protected.contains(&group) || chosen.contains(&group) {
                continue;
            }
            if !kept && state.kept.holds(tier, group) {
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

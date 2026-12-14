//! The eviction ordering key of routed weight groups and the per-tier indexes
//! sorted by it.
//!
//! Both evicting policies order victims by one `u64` key per group, smallest
//! first, never-keyed groups (key 0) before all others:
//!
//! - `LeastRecentlyUsed`: the key is a stamp from a clock that ticks per use.
//! - `DecayedFrequency`: the key is the bit pattern of
//!   `log2(value) + last / HALF_LIFE_DECISIONS`, where `value` is the group's
//!   exponentially decayed use count as of decision `last`. Decay is uniform,
//!   so this static key orders groups exactly as their current decayed values
//!   and never needs re-keying as time passes. Keys are finite and
//!   non-negative, so `f64::to_bits` preserves their order.

use super::weight_eviction::Tier;
use super::*;

/// Half-life of a recorded use, in decisions: 8 tokens times 43 layers, one
/// decision per layer routing step.
pub(super) const HALF_LIFE_DECISIONS: f64 = 344.0;

fn decision_time(now: u64) -> f64 {
    now as f64 / HALF_LIFE_DECISIONS
}

/// The key after a use at decision `now` of a group whose key was `old`
/// (0 when it has never been used).
pub(super) fn decayed_key_after_use(old: u64, now: u64) -> u64 {
    let time = decision_time(now);
    let key = if old == 0 {
        time
    } else {
        // 2^(k_old - now / H) is the value decayed up to `now`.
        let decayed = (f64::from_bits(old) - time).exp2();
        decayed.ln_1p() / std::f64::consts::LN_2 + time
    };
    if key.is_finite() && key > 0.0 {
        key.to_bits()
    } else {
        time.to_bits()
    }
}

#[derive(Default)]
pub(super) struct EvictionOrder {
    keys: BTreeMap<WeightGroupId, u64>,
    clock: u64,
    /// Routed groups believed device-resident, keyed by current key. Entries
    /// are lazily dropped; victim choice falls back to a full scan.
    device: BTreeSet<(u64, WeightGroupId)>,
    host: BTreeSet<(u64, WeightGroupId)>,
    /// While deferring: each group's key before its first deferred use and
    /// the decisions its uses are replayed at.
    deferred: Option<BTreeMap<WeightGroupId, (u64, Vec<u64>)>>,
    /// The decision the next deferred uses are replayed at.
    pub(super) replay_at: Option<u64>,
}

impl EvictionOrder {
    pub(super) fn indexed(&self, tier: Tier) -> &BTreeSet<(u64, WeightGroupId)> {
        match tier {
            Tier::Device => &self.device,
            Tier::Host => &self.host,
        }
    }

    pub(super) fn key(&self, group: WeightGroupId) -> u64 {
        self.keys.get(&group).copied().unwrap_or(0)
    }

    pub(super) fn index(&mut self, tier: Tier, group: WeightGroupId) {
        let entry = (self.key(group), group);
        match tier {
            Tier::Device => self.device.insert(entry),
            Tier::Host => self.host.insert(entry),
        };
    }

    pub(super) fn unindex(&mut self, tier: Tier, entry: &(u64, WeightGroupId)) {
        match tier {
            Tier::Device => self.device.remove(entry),
            Tier::Host => self.host.remove(entry),
        };
    }

    pub(super) fn clear_indexes(&mut self) {
        self.device.clear();
        self.host.clear();
    }

    fn rekey(&mut self, group: WeightGroupId, new: u64) {
        let old = self.keys.insert(group, new).unwrap_or(0);
        for set in [&mut self.device, &mut self.host] {
            if set.remove(&(old, group)) {
                set.insert((new, group));
            }
        }
    }

    pub(super) fn touch_recency(&mut self, group: WeightGroupId) {
        self.clock = self.clock.saturating_add(1);
        self.rekey(group, self.clock);
    }

    /// Decayed frequency: one decision used every group of `routed` once. A
    /// decision with no routed group does not advance the clock. While uses
    /// are deferred the keys still follow the decisions as they happen, and
    /// each use is also kept for replay at `replay_at` (default: now).
    pub(super) fn record_decision(&mut self, routed: impl IntoIterator<Item = WeightGroupId>) {
        let mut routed = routed.into_iter().peekable();
        if routed.peek().is_none() {
            return;
        }
        self.clock = self.clock.saturating_add(1);
        let now = self.clock;
        let mut deferred = self.deferred.take();
        for group in routed {
            let old = self.key(group);
            if let Some(deferred) = deferred.as_mut() {
                let uses = &mut deferred.entry(group).or_insert((old, Vec::new())).1;
                uses.push(self.replay_at.unwrap_or(now));
            }
            self.rekey(group, decayed_key_after_use(old, now));
        }
        self.deferred = deferred;
    }

    /// Starts keeping uses for `replay_deferred`.
    pub(super) fn defer_use_times(&mut self) {
        self.deferred.get_or_insert_with(BTreeMap::new);
    }

    /// Re-keys every group used since `defer_use_times` as if its uses had
    /// been recorded at their replay decisions, in increasing order, so
    /// decisions made out of order leave the keys they would have left in
    /// order.
    pub(super) fn replay_deferred(&mut self) {
        for (group, (old, mut times)) in self.deferred.take().unwrap_or_default() {
            times.sort_unstable();
            let key = times
                .iter()
                .fold(old, |key, &now| decayed_key_after_use(key, now));
            if let Some(&last) = times.last() {
                self.clock = self.clock.max(last);
            }
            self.rekey(group, key);
        }
    }

    pub(super) const fn clock(&self) -> u64 {
        self.clock
    }
}

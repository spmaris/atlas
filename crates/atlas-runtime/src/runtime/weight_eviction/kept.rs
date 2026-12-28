//! The experts that decided prompt rows have still to run.
//!
//! Prompt rows decide a layer's experts long before the last of them runs. Its
//! groups are kept: another group is evicted before them. This is a preference
//! and never a reason to refuse a load (`choose_victim`). Per tier the kept
//! groups take at most half of the store, so that the other half still follows
//! the policy; what does not fit is not kept there.

use super::*;
use crate::runtime::weight_residency::WeightResidency;

pub(super) struct KeptGroup {
    /// Decided rows that have not run the group yet.
    pub(super) rows: usize,
    pub(super) bytes: u64,
    pub(super) device: bool,
    pub(super) host: bool,
}

/// Bounded by the plan's routed groups: each is here at most once.
#[derive(Default)]
pub(super) struct KeptGroups {
    pub(super) groups: BTreeMap<WeightGroupId, KeptGroup>,
    pub(super) device_bytes: u64,
    pub(super) host_bytes: u64,
}

impl KeptGroups {
    pub(super) fn holds(&self, tier: Tier, group: WeightGroupId) -> bool {
        self.groups.get(&group).is_some_and(|kept| match tier {
            Tier::Device => kept.device,
            Tier::Host => kept.host,
        })
    }

    pub(super) fn any(&self, tier: Tier) -> bool {
        match tier {
            Tier::Device => self.device_bytes > 0,
            Tier::Host => self.host_bytes > 0,
        }
    }
}

/// Counts `bytes` in `held` if they stay within `limit`.
fn count_within(held: &mut u64, bytes: u64, limit: u64) -> bool {
    match held.checked_add(bytes) {
        Some(total) if total <= limit => {
            *held = total;
            true
        }
        Some(_) | None => false,
    }
}

impl<A: DeviceAllocation> WeightResidency<A> {
    /// One prompt row has decided `groups`: they are kept until it has run
    /// them (`release_kept`). Nothing is kept where nothing is evicted.
    pub(in crate::runtime) fn keep_for_row(
        &mut self,
        groups: impl IntoIterator<Item = WeightGroupId>,
    ) {
        if !self.eviction.policy.evicts() || self.eviction.routed_resident {
            return;
        }
        let device_limit = self.device_store.capacity().bytes() / 2;
        let host_limit = self.host_store.capacity().bytes() / 2;
        #[cfg(test)]
        let (device_limit, host_limit) = match self.eviction.keep_without_limit {
            true => (u64::MAX, u64::MAX),
            false => (device_limit, host_limit),
        };
        let kept = &mut self.eviction.kept;
        for group in groups {
            if let Some(held) = kept.groups.get_mut(&group) {
                held.rows = held.rows.saturating_add(1);
                continue;
            }
            let bytes = match self.expected_groups.get(&group) {
                Some(expected) if self.eviction.routed.contains(&group) => expected.byte_len,
                Some(_) | None => continue,
            };
            let device = count_within(&mut kept.device_bytes, bytes, device_limit);
            let host = count_within(&mut kept.host_bytes, bytes, host_limit);
            kept.groups.insert(
                group,
                KeptGroup {
                    rows: 1,
                    bytes,
                    device,
                    host,
                },
            );
        }
    }

    /// One row has run `groups`; the last row's release ends their keeping.
    pub(in crate::runtime) fn release_kept(
        &mut self,
        groups: impl IntoIterator<Item = WeightGroupId>,
    ) {
        let kept = &mut self.eviction.kept;
        for group in groups {
            let done = match kept.groups.get_mut(&group) {
                Some(held) => {
                    held.rows = held.rows.saturating_sub(1);
                    held.rows == 0
                }
                None => false,
            };
            if !done {
                continue;
            }
            if let Some(gone) = kept.groups.remove(&group) {
                if gone.device {
                    kept.device_bytes = kept.device_bytes.saturating_sub(gone.bytes);
                }
                if gone.host {
                    kept.host_bytes = kept.host_bytes.saturating_sub(gone.bytes);
                }
            }
        }
    }

    pub(in crate::runtime) fn clear_kept(&mut self) {
        #[cfg(test)]
        {
            self.eviction.kept_unreleased += self.eviction.kept.groups.len();
        }
        self.eviction.kept = KeptGroups::default();
    }

    pub(in crate::runtime) fn keeps(&self, tier: Tier, group: WeightGroupId) -> bool {
        self.eviction.kept.holds(tier, group)
    }

    /// Whether the host store could take `wanted` bytes without evicting a
    /// protected or a kept group.
    pub(in crate::runtime) fn host_room_beside_kept(&self, wanted: u64) -> bool {
        let mut room = self.host_store.available_bytes();
        let mut residents = self.host_store.groups();
        while room < wanted {
            let resident = match residents.next() {
                Some(value) => value,
                None => return false,
            };
            let group = resident.group_id();
            let state = &self.eviction;
            if state.routed.contains(&group)
                && !state.protected.contains(&group)
                && !state.kept.holds(Tier::Host, group)
            {
                room = room.saturating_add(resident.byte_len());
            }
        }
        true
    }
}

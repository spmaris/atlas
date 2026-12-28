//! The weight groups that launches have read since the last wait that
//! succeeded. Only the allocation of such a group needs a barrier before it is
//! overwritten.

use super::*;

/// A list without duplicates: it holds the experts of one stage, so it stays
/// short, and it keeps its capacity.
#[derive(Default)]
pub(super) struct LaunchedWeights {
    groups: Vec<WeightGroupId>,
}

impl LaunchedWeights {
    pub(super) const fn new() -> Self {
        Self { groups: Vec::new() }
    }

    pub(super) fn insert(&mut self, group: WeightGroupId) {
        if !self.groups.contains(&group) {
            self.groups.push(group);
        }
    }

    pub(super) fn contains_any(&self, groups: &[WeightGroupId]) -> bool {
        groups.iter().any(|group| self.groups.contains(group))
    }

    /// Only after a wait that succeeded.
    pub(super) fn clear(&mut self) {
        self.groups.clear();
    }

    #[cfg(test)]
    pub(super) fn groups(&self) -> &[WeightGroupId] {
        &self.groups
    }
}

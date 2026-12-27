use std::collections::BTreeSet;

use atlas_core::{ModelPlan, OperationKind, WeightGroupId};

use super::build_expected_groups;
use crate::RuntimeError;

pub(super) fn host_read_groups(plan: &ModelPlan) -> BTreeSet<WeightGroupId> {
    let mut host_read = BTreeSet::new();
    for operation in plan.operations() {
        if matches!(operation.kind(), OperationKind::Routing { .. })
            && operation
                .routing()
                .is_some_and(crate::scheduler::router_reads_host_data)
        {
            host_read.extend(operation.required_weight_groups());
        }
    }
    host_read
}

/// Host store bytes that suffice under an evicting `WeightEvictionPolicy`
/// when the host tier is only a staging area for the device tier.
///
/// The sum of the groups a router keeps on the host, the routed groups one
/// operation may have active at once, and the largest required group while it
/// is in flight to the device.
pub fn host_staging_bytes(plan: &ModelPlan) -> Result<u64, RuntimeError> {
    let expected = match build_expected_groups(plan) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let size = |group: WeightGroupId| -> Result<u64, RuntimeError> {
        match expected.get(&group) {
            Some(value) => Ok(value.byte_len),
            None => Err(RuntimeError::UnknownWeightGroup { group }),
        }
    };
    let mut kept = 0_u64;
    for group in host_read_groups(plan) {
        let bytes = match size(group) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        kept = match kept.checked_add(bytes) {
            Some(value) => value,
            None => return Err(RuntimeError::GroupByteLengthOverflow { group }),
        };
    }
    let mut routed: Option<(WeightGroupId, u64)> = None;
    let mut required = BTreeSet::new();
    for operation in plan.operations() {
        required.extend(operation.required_weight_groups());
        if let Some(groups) = operation.routed_weight_groups() {
            let mut largest: Option<(WeightGroupId, u64)> = None;
            for group in groups.candidates() {
                let bytes = match size(group) {
                    Ok(value) => value,
                    Err(error) => return Err(error),
                };
                if largest.is_none_or(|(_, best)| bytes > best) {
                    largest = Some((group, bytes));
                }
            }
            if let Some((group, bytes)) = largest {
                let active = match u64::try_from(groups.max_active()) {
                    Ok(value) => value,
                    Err(_) => return Err(RuntimeError::GroupByteLengthOverflow { group }),
                };
                let total = match active.checked_mul(bytes) {
                    Some(value) => value,
                    None => return Err(RuntimeError::GroupByteLengthOverflow { group }),
                };
                if routed.is_none_or(|(_, best)| total > best) {
                    routed = Some((group, total));
                }
            }
        }
    }
    let mut in_flight: Option<(WeightGroupId, u64)> = None;
    for group in required {
        let bytes = match size(group) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        if in_flight.is_none_or(|(_, best)| bytes > best) {
            in_flight = Some((group, bytes));
        }
    }
    let mut total = kept;
    for (group, bytes) in [routed, in_flight].into_iter().flatten() {
        total = match total.checked_add(bytes) {
            Some(value) => value,
            None => return Err(RuntimeError::GroupByteLengthOverflow { group }),
        };
    }
    Ok(total)
}

/// Bytes of every routed weight group of the plan: what holding all experts
/// resident on the device takes.
pub fn routed_weight_bytes(plan: &ModelPlan) -> Result<u64, RuntimeError> {
    let expected = match build_expected_groups(plan) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let mut routed = BTreeSet::new();
    for operation in plan.operations() {
        if let Some(groups) = operation.routed_weight_groups() {
            routed.extend(groups.candidates());
        }
    }
    let mut total = 0_u64;
    for group in routed {
        let bytes = match expected.get(&group) {
            Some(value) => value.byte_len,
            None => return Err(RuntimeError::UnknownWeightGroup { group }),
        };
        total = match total.checked_add(bytes) {
            Some(value) => value,
            None => return Err(RuntimeError::GroupByteLengthOverflow { group }),
        };
    }
    Ok(total)
}

/// The groups a run with resident experts keeps on the device: the required
/// and the routed groups of every operation, those of the draft head too with
/// `draft`, but not the token embeddings, which are read by row.
fn resident_groups(plan: &ModelPlan, draft: bool) -> BTreeSet<WeightGroupId> {
    let operations = match draft {
        true => plan.walk_operations(),
        false => plan.operations(),
    };
    let mut resident = BTreeSet::new();
    for operation in operations {
        resident.extend(operation.required_weight_groups());
        if let Some(groups) = operation.routed_weight_groups() {
            resident.extend(groups.candidates());
        }
    }
    let embeddings = operations
        .iter()
        .find(|operation| operation.kind() == &OperationKind::Embedding)
        .and_then(|operation| operation.required_weight_groups().next());
    if let Some(group) = embeddings {
        resident.remove(&group);
    }
    resident
}

/// Bytes of all weights a run with resident experts keeps on the device: the
/// required and the routed groups of every operation, those of the draft head
/// too with `draft`, but not the token embeddings, which are read by row.
pub fn resident_weight_bytes(plan: &ModelPlan, draft: bool) -> Result<u64, RuntimeError> {
    let expected = match build_expected_groups(plan) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let mut total = 0_u64;
    for group in resident_groups(plan, draft) {
        let bytes = match expected.get(&group) {
            Some(value) => value.byte_len,
            None => return Err(RuntimeError::UnknownWeightGroup { group }),
        };
        total = match total.checked_add(bytes) {
            Some(value) => value,
            None => return Err(RuntimeError::GroupByteLengthOverflow { group }),
        };
    }
    Ok(total)
}

/// Weight bytes a device store may hold so that its allocations, each counted
/// as `footprint` of its length, take at most `available` bytes.
///
/// The store counts the bytes of its groups, the device what its allocator
/// hands out, and every tensor is an allocation of its own. The groups every
/// walk needs are taken as resident, those of the draft head only with `draft`
/// and never the token embeddings, which are read by row; then as many bytes of
/// routed groups as fit whichever of them the store holds. A plan without routed
/// groups gets `available` less the difference for its other groups.
pub fn device_weight_bytes_within(
    plan: &ModelPlan,
    draft: bool,
    available: u64,
    footprint: fn(u64) -> u64,
) -> Result<u64, RuntimeError> {
    let expected = match build_expected_groups(plan) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let mut routed = BTreeSet::new();
    for operation in plan.walk_operations() {
        if let Some(groups) = operation.routed_weight_groups() {
            routed.extend(groups.candidates());
        }
    }
    let (mut fixed, mut fixed_taken) = (0_u64, 0_u64);
    let mut experts = Vec::new();
    for id in resident_groups(plan, draft) {
        let group = match expected.get(&id) {
            Some(value) => value,
            None => return Err(RuntimeError::UnknownWeightGroup { group: id }),
        };
        let mut taken = 0_u64;
        for tensor in &group.tensors {
            taken = match taken.checked_add(footprint(tensor.byte_len)) {
                Some(value) => value,
                None => return Err(RuntimeError::GroupByteLengthOverflow { group: id }),
            };
        }
        if routed.contains(&id) {
            experts.push((taken, group.byte_len));
            continue;
        }
        (fixed, fixed_taken) = match (
            fixed.checked_add(group.byte_len),
            fixed_taken.checked_add(taken),
        ) {
            (Some(bytes), Some(taken)) => (bytes, taken),
            _ => return Err(RuntimeError::GroupByteLengthOverflow { group: id }),
        };
    }
    let rest = available.saturating_sub(fixed_taken);
    Ok(available.min(fixed.saturating_add(routed_bytes_within(rest, &experts))))
}

/// Bytes of routed groups that may be held so that their allocations fit `rest`,
/// whichever groups they are. Each group is given as what its allocations take
/// and what it holds. The one that takes the most per byte held decides: a small
/// group may be that one without having the largest footprint. `rest` without
/// any group.
fn routed_bytes_within(rest: u64, groups: &[(u64, u64)]) -> u64 {
    groups
        .iter()
        .filter_map(|&(taken, bytes)| Some(rest.checked_div(taken)?.saturating_mul(bytes)))
        .min()
        .unwrap_or(rest)
}

#[cfg(test)]
#[path = "host_staging_tests.rs"]
mod tests;

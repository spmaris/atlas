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

/// Bytes of all weights a run with resident experts keeps on the device: the
/// required and the routed groups of every operation, those of the draft head
/// too with `draft`, but not the token embeddings, which are read by row.
pub fn resident_weight_bytes(plan: &ModelPlan, draft: bool) -> Result<u64, RuntimeError> {
    let expected = match build_expected_groups(plan) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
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
    let mut total = 0_u64;
    for group in resident {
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

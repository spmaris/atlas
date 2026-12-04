use std::collections::{BTreeMap, BTreeSet};

use super::{Operation, OperationKind};
use crate::{
    PlanError, StoredDType, TensorId, TensorRole, TensorSpec, WeightGroup, WeightGroupId,
    WeightGroupKind,
};

pub(super) fn validate_expert_operation(
    operation: &Operation,
    metadata: crate::ExpertPlan,
    groups: &BTreeMap<WeightGroupId, WeightGroup>,
    tensors: &BTreeMap<TensorId, TensorSpec>,
) -> Result<(), crate::ExpertPlanError> {
    let layer = match operation.kind() {
        OperationKind::SparseExperts { layer } => *layer,
        _ => return Err(crate::ExpertPlanError::Contract),
    };
    let routed = match operation.routed_weight_groups() {
        Some(v) => v,
        None => return Err(crate::ExpertPlanError::Contract),
    };
    for id in routed.candidates() {
        let group = match groups.get(&id) {
            Some(g) if matches!(g.kind(),WeightGroupKind::Expert{layer:l,..} if *l==layer) => g,
            _ => return Err(crate::ExpertPlanError::Contract),
        };
        for m in group.members() {
            let tensor = match tensors.get(&m.tensor()) {
                Some(t) => t,
                None => return Err(crate::ExpertPlanError::Contract),
            };
            match m.role() {
                TensorRole::ExpertGateWeight
                | TensorRole::ExpertUpWeight
                | TensorRole::ExpertDownWeight => {
                    match metadata.validate_projection(m.role(), tensor) {
                        Ok(()) => {}
                        Err(e) => return Err(e),
                    }
                }
                TensorRole::ExpertGateScale
                | TensorRole::ExpertUpScale
                | TensorRole::ExpertDownScale
                    if tensor.stored_dtype() == StoredDType::F8E8M0 => {}
                _ => return Err(crate::ExpertPlanError::Contract),
            }
        }
    }
    validate_shared_expert(operation, metadata, layer, groups, tensors)
}
fn validate_shared_expert(
    operation: &Operation,
    metadata: crate::ExpertPlan,
    layer: u32,
    groups: &BTreeMap<WeightGroupId, WeightGroup>,
    tensors: &BTreeMap<TensorId, TensorSpec>,
) -> Result<(), crate::ExpertPlanError> {
    let shared = match metadata.shared_group() {
        Some(value) => value,
        None => return Ok(()),
    };
    let group = match groups.get(&shared) {
        Some(g)
            if matches!(g.kind(), WeightGroupKind::SharedExpert { layer: l } if *l == layer)
                && operation.required_weight_groups().any(|id| id == shared) =>
        {
            g
        }
        _ => return Err(crate::ExpertPlanError::SharedGroup),
    };
    let mut roles = BTreeSet::new();
    let mut ids = BTreeSet::new();
    for member in group.members() {
        let known = matches!(
            member.role(),
            TensorRole::ExpertGateWeight
                | TensorRole::ExpertGateScale
                | TensorRole::ExpertUpWeight
                | TensorRole::ExpertUpScale
                | TensorRole::ExpertDownWeight
                | TensorRole::ExpertDownScale
        );
        if !known || !roles.insert(member.role()) || !ids.insert(member.tensor()) {
            return Err(crate::ExpertPlanError::SharedProjection);
        }
    }
    let mut used = 0;
    for (weight_role, scale_role) in [
        (TensorRole::ExpertGateWeight, TensorRole::ExpertGateScale),
        (TensorRole::ExpertUpWeight, TensorRole::ExpertUpScale),
        (TensorRole::ExpertDownWeight, TensorRole::ExpertDownScale),
    ] {
        let find = |role: TensorRole| {
            group
                .members()
                .find(|member| member.role() == role)
                .and_then(|member| tensors.get(&member.tensor()))
        };
        let weight = match find(weight_role) {
            Some(value) => value,
            None => return Err(crate::ExpertPlanError::SharedProjection),
        };
        let scale = find(scale_role);
        match metadata.validate_shared_projection(weight_role, weight, scale) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        used += 1 + usize::from(scale.is_some());
    }
    if used != group.members().len() {
        return Err(crate::ExpertPlanError::SharedProjection);
    }
    Ok(())
}
pub(super) fn validate_expert_roles(
    group: &WeightGroup,
    tensors: &BTreeMap<TensorId, TensorSpec>,
) -> Result<(), PlanError> {
    let mut roles = BTreeSet::new();
    for member in group.members() {
        if !roles.insert(member.role()) {
            return Err(PlanError::DuplicateTensorRole {
                group: group.id(),
                role: member.role(),
            });
        }
    }
    for role in [
        TensorRole::ExpertGateWeight,
        TensorRole::ExpertUpWeight,
        TensorRole::ExpertDownWeight,
    ] {
        if !roles.contains(&role) {
            return Err(PlanError::MissingExpertTensorRole {
                group: group.id(),
                role,
            });
        }
    }
    for (weight_role, scale_role) in [
        (TensorRole::ExpertGateWeight, TensorRole::ExpertGateScale),
        (TensorRole::ExpertUpWeight, TensorRole::ExpertUpScale),
        (TensorRole::ExpertDownWeight, TensorRole::ExpertDownScale),
    ] {
        let weight_id = match group.members().find_map(|member| {
            if member.role() == weight_role {
                Some(member.tensor())
            } else {
                None
            }
        }) {
            Some(value) => value,
            None => {
                return Err(PlanError::MissingExpertTensorRole {
                    group: group.id(),
                    role: weight_role,
                });
            }
        };
        let scale_id = match tensors.get(&weight_id).and_then(TensorSpec::quantization) {
            Some(quantization) => quantization.scale(),
            None => None,
        };
        if let Some(expected) = scale_id {
            let actual = match group.members().find_map(|member| {
                if member.role() == scale_role {
                    Some(member.tensor())
                } else {
                    None
                }
            }) {
                Some(value) => value,
                None => {
                    return Err(PlanError::MissingExpertTensorRole {
                        group: group.id(),
                        role: scale_role,
                    });
                }
            };
            if actual != expected {
                return Err(PlanError::ExpertScaleRoleMismatch {
                    group: group.id(),
                    role: scale_role,
                    expected,
                    actual,
                });
            }
        }
    }
    Ok(())
}
